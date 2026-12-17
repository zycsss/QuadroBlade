"""System-identification flight for sim-to-real data (thrust ceiling, thrust vs battery voltage, motor and
attitude response, delay). One flight of about 100 s, same command path as the race policies
(attitude mode -> force2pwm -> firmware battery compensation -> motors).

    ./fly.sh --controller sysid_controller.py          (a person starts every flight, as always)

Modules (ADR_SYSID_MODULES, default "A,B,C,D,E,F,G,H,I,A"; each module escalates level by level and stops
escalating when the previous level came close to a safety limit):
    A  reference hover 5 s at 0.9 m (hover thrust, voltage at hover; flown first and last -> drift)
    B  thrust ladder: level attitude, 0.5 .. 1.0 x max thrust for 0.25 s each, back to hover in between
    C  sudden full thrust from hover for 0.15 / 0.25 / 0.30 s (voltage sag, ceiling, motor rise time)
    D  sustained high load: full / minimum thrust bang-bang around 1.1 m for 3 s (~50 % duty)
    E  thrust cut to minimum for 0.15 / 0.25 s (motor spin-down, voltage recovery)
    F  drop and brake: minimum thrust for 0.20 / 0.27 / 0.33 s from 1.6 m, then full thrust until vz >= 0
       (the race failure: braking a descent with the real thrust ceiling)
    G  tilted full thrust: 30 deg / 45 deg toward the freest direction for 0.2 s (thrust + attitude margin)
    H  attitude steps at hover thrust: roll and pitch +-10 / +-20 deg pairs, yaw +-30 deg (inner loop, inertia)
    I  delay pulses: 5 x roll +-6 deg for 0.08 s each (end-to-end delay)

Test point: start position (x, y) at 0.9 m, or ADR_SYSID_XY="x,y". Lateral modules use the direction with
the most free space (gates, obstacles and the config safety limits); G is skipped below 0.9 m clearance.
Safety (every step): 0.30 m < z < 1.85 m (the config limit is 2.0 m), horizontal distance to the test point,
tilt < 55 deg, descent < 3.2 m/s, distance to gates / obstacles / limits. Any violation -> stop the module,
hover at the test point, final reference hover, end (deploy then returns to start and lands as usual).
ADR_SYSID_THRUST_MAX_FRAC (default 1.0) caps every open-loop thrust (e.g. 0.9 for a low ceiling room).

Log: flight_logs/<FLY_STAMP or time>_sysid.npz (every step: time, wall clock, pos, vel, quat, ang_vel, action,
phase id) + meta (phase names, module/level table, parameters). Analysis: scripts/analyze_sysid.py.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from crazyflow.dynamics import load_params as load_dynamics_params
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control import Controller
from lsy_drone_racing.envs.race_core import build_action_space

G = 9.81
Z_MIN, Z_MAX = 0.30, 1.85
TILT_ABORT = math.radians(55)
VZ_ABORT = -3.2
PD_TILT = math.radians(35)
KP = np.array([6.0, 6.0, 9.0])
KD = np.array([4.0, 4.0, 5.0])
KI_Z = 3.0


class Abort(Exception):
    """Raised into the flight script when a safety limit is hit."""


class SysIdController(Controller):
    def __init__(self, obs, info, config):
        super().__init__(obs, info, config)
        self._freq = int(config.env.freq)
        self._dt = 1.0 / self._freq
        params = load_dynamics_params(config.sim.dynamics, config.sim.drone)
        self._mass = float(params["mass"])
        space = build_action_space("attitude", config.sim.drone, config.sim.dynamics)
        self._t_min, self._t_max = float(space.low[3]), float(space.high[3])
        self._cap = float(os.environ.get("ADR_SYSID_THRUST_MAX_FRAC", "1.0"))
        self._modules = [m.strip().upper() for m in
                         os.environ.get("ADR_SYSID_MODULES", "A,B,C,D,E,F,G,H,I,A").split(",") if m.strip()]
        p0 = np.asarray(obs["pos"], float)
        self._yaw0 = float(R.from_quat(obs["quat"]).as_euler("xyz")[2])
        xy = os.environ.get("ADR_SYSID_XY")
        self._xy = np.array([float(v) for v in xy.split(",")]) if xy else p0[:2].copy()
        self._z0 = 0.9
        lim = config.env.track.get("safety_limits", {})
        self._lo = np.asarray(lim.get("pos_limit_low", [-2.5, -1.5, 0.0]), float)
        self._hi = np.asarray(lim.get("pos_limit_high", [2.5, 1.5, 2.0]), float)
        self._gates = np.asarray(obs["gates_pos"], float).reshape(-1, 3)
        self._obst = np.asarray(obs["obstacles_pos"], float).reshape(-1, 3)
        self._clear = {d: self._clearance(np.array(v)) for d, v in
                       {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}.items()}
        self._dir_name = max(self._clear, key=self._clear.get)
        self._dir = np.array({"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}[self._dir_name], float)
        self._r_max = 1.3
        self._i_z = 0.0
        self._t_hover = self._mass * G
        self._hover_samples = []
        self._obs = obs
        self._tick = 0
        self._phase = "init"
        self._phases = ["init"]
        self._levels = []  # (module, level, start step, end step, stats)
        self._lvl = None
        self._finished = False
        self._aborted = None
        self._recovering = False
        self._gen = self._script()
        next(self._gen)
        self._log = {k: [] for k in ("t", "wall", "pos", "vel", "quat", "ang_vel", "action", "phase", "t_hover")}
        self._meta = dict(mass=self._mass, thrust_min=self._t_min, thrust_max=self._t_max, cap=self._cap,
                          modules=self._modules, test_xy=self._xy.tolist(), z0=self._z0, yaw0=self._yaw0,
                          clearance=self._clear, lateral_dir=self._dir_name, freq=self._freq,
                          start_unix_time=time.time())
        stamp = os.environ.get("FLY_STAMP") or time.strftime("%Y%m%d_%H%M%S")
        log_dir = os.environ.get("ADR_LOG_DIR", str(Path(__file__).parents[4] / "flight_logs"))
        self._log_path = Path(log_dir) / f"{stamp}_sysid.npz" if log_dir else None
        self._saved = False
        atexit.register(self._save)
        print(f"[sysid] test point {self._xy.round(2).tolist()} z0 {self._z0}, lateral {self._dir_name} "
              f"(clearance {', '.join(f'{k} {v:.2f}' for k, v in self._clear.items())} m), modules "
              f"{','.join(self._modules)}, thrust cap {self._cap}", flush=True)

    # ---- geometry / safety -------------------------------------------------------------------------
    def _clearance(self, d):
        """Free distance from the test point along d at flight height (gates, obstacles, limits)."""
        for s in np.arange(0.0, 3.0, 0.05):
            p = self._xy + d * s
            if np.any(p < self._lo[:2] + 0.25) or np.any(p > self._hi[:2] - 0.25):
                return float(s)
            if len(self._obst) and np.min(np.linalg.norm(self._obst[:, :2] - p, axis=1)) < 0.35:
                return float(s)
            if len(self._gates) and np.min(np.linalg.norm(self._gates[:, :2] - p, axis=1)) < 0.55:
                return float(s)
        return 3.0

    def _violation(self, obs):
        p, v = np.asarray(obs["pos"], float), np.asarray(obs["vel"], float)
        tilt = math.acos(float(np.clip(R.from_quat(obs["quat"]).as_matrix()[2, 2], -1, 1)))
        if self._tick < self._freq * 1.0:  # take-off from the ground
            return None
        if p[2] < Z_MIN or p[2] > Z_MAX:
            return f"z {p[2]:.2f}"
        if np.linalg.norm(p[:2] - self._xy) > self._r_max:
            return f"distance {np.linalg.norm(p[:2] - self._xy):.2f}"
        if tilt > TILT_ABORT:
            return f"tilt {math.degrees(tilt):.0f}"
        if v[2] < VZ_ABORT:
            return f"vz {v[2]:.2f}"
        if np.any(p < self._lo + [0.1, 0.1, -1]) or np.any(p > self._hi - [0.1, 0.1, 0.1]):
            return "safety limits"
        if len(self._obst) and np.min(np.linalg.norm(self._obst[:, :2] - p[:2], axis=1)) < 0.2:
            return "obstacle"
        if len(self._gates) and np.min(np.linalg.norm(self._gates - p, axis=1)) < 0.4:
            return "gate"
        return None

    # ---- low level commands -----------------------------------------------------------------------
    def _att(self, z_axis, thrust, yaw=None):
        yaw = self._yaw0 if yaw is None else yaw
        z = z_axis / np.linalg.norm(z_axis)
        x_c = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        y = np.cross(z, x_c)
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        eul = R.from_matrix(np.vstack([x, y, z]).T).as_euler("xyz")
        t = float(np.clip(thrust, self._t_min, self._t_max))
        return np.array([eul[0], eul[1], eul[2], t], dtype=np.float32)

    def _tilted(self, direction_xy, tilt):
        d = np.asarray(direction_xy, float)
        n = np.linalg.norm(d)
        d = d / n if n > 0 else d
        return np.array([d[0] * math.sin(tilt), d[1] * math.sin(tilt), math.cos(tilt)])

    def _frac(self, f):
        return min(f, self._cap) * self._t_max

    def _pd(self, target, vel_ref=None, yaw=None, integrate=True):
        obs = self._obs
        p, v = np.asarray(obs["pos"], float), np.asarray(obs["vel"], float)
        e = target - p
        ev = (np.zeros(3) if vel_ref is None else vel_ref) - v
        if integrate:
            self._i_z = float(np.clip(self._i_z + e[2] * self._dt, -0.3, 0.3))
        a = KP * e + KD * ev
        a[2] += KI_Z * self._i_z + G
        az = max(float(a[2]), 0.5)  # never ask for a downward push; limit the tilt w.r.t. this
        a_h = a[:2]
        max_h = az * math.tan(PD_TILT)
        if np.linalg.norm(a_h) > max_h:
            a_h = a_h / np.linalg.norm(a_h) * max_h
        acc = np.array([a_h[0], a_h[1], az])
        z_axis_now = R.from_quat(obs["quat"]).as_matrix()[:, 2]
        thrust = self._mass * float(acc @ z_axis_now) * (self._t_hover / (self._mass * G))
        return self._att(acc, thrust, yaw)

    # ---- segments (generators yielding actions) -----------------------------------------------------
    def _set(self, name):
        self._phase = name
        if name not in self._phases:
            self._phases.append(name)

    def _hold(self, target, dur=None, settle=False, yaw=None, name="hold", learn=False):
        self._set(name)
        t0, n_ok = self._tick, 0
        while True:
            p, v = np.asarray(self._obs["pos"], float), np.asarray(self._obs["vel"], float)
            el = self._tick - t0
            if settle:
                ok = np.linalg.norm(target - p) < 0.06 and np.linalg.norm(v) < 0.15
                n_ok = n_ok + 1 if ok else 0
                if (n_ok >= 0.5 * self._freq and el >= 0.6 * self._freq) or el >= 4.0 * self._freq:
                    return
            elif el >= dur * self._freq:
                return
            act = self._pd(target, yaw=yaw)
            if learn and el > 1.0 * self._freq:
                self._hover_samples.append(float(act[3]) * math.cos(math.acos(min(
                    1.0, R.from_quat(self._obs["quat"]).as_matrix()[2, 2]))))
            yield act

    def _move(self, target, speed=0.5, name="move"):
        self._set(name)
        start = np.asarray(self._obs["pos"], float)
        dist = np.linalg.norm(target - start)
        n = max(1, int(dist / speed * self._freq))
        for k in range(n):
            ref = start + (target - start) * (k + 1) / n
            yield self._pd(ref, vel_ref=(target - start) / max(dist, 1e-6) * speed)
        yield from self._hold(target, settle=True, name=name)

    def _open(self, z_axis, thrust, dur, name):
        self._set(name)
        for _ in range(max(1, int(round(dur * self._freq)))):
            yield self._att(z_axis, thrust)

    def _brake_up(self, max_t, name):
        """Full thrust, level, until the drone stops descending."""
        self._set(name)
        for _ in range(int(max_t * self._freq)):
            if float(self._obs["vel"][2]) >= 0.0:
                return
            yield self._att(np.array([0, 0, 1.0]), self._frac(1.0))

    def _bangbang(self, z_ref, dur, name):
        self._set(name)
        for _ in range(int(dur * self._freq)):
            z, vz = float(self._obs["pos"][2]), float(self._obs["vel"][2])
            high = (z - z_ref) + 0.2 * vz < 0.0
            yield self._att(np.array([0, 0, 1.0]), self._frac(1.0) if high else self._t_min)

    # ---- levels and modules -------------------------------------------------------------------------
    def _level(self, module, level):
        self._end_level()
        self._lvl = dict(module=module, level=level, start=self._tick, zmin=9.0, zmax=-9.0, dmax=0.0)

    def _end_level(self):
        if self._lvl is not None:
            self._lvl["end"] = self._tick
            self._levels.append(self._lvl)
            self._lvl = None

    def _last(self):
        return self._levels[-1] if self._levels else None

    def _home(self, z=None):
        return np.array([self._xy[0], self._xy[1], self._z0 if z is None else z])

    def _mod_A(self, tag):
        self._level(tag, 0)
        yield from self._hold(self._home(), settle=True, name=f"{tag} settle")
        self._hover_samples = []
        yield from self._hold(self._home(), dur=5.0, name=f"{tag} hover", learn=True)
        if len(self._hover_samples) > 20:
            self._t_hover = float(np.median(self._hover_samples))

    def _mod_B(self):
        up = np.array([0, 0, 1.0])
        for i, f in enumerate([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]):
            if f > self._cap + 1e-9:
                break
            self._level("B", i)
            yield from self._hold(self._home(0.8), settle=True, name="B settle")
            yield from self._open(up, self._frac(f), 0.25, f"B thrust {f:.1f}")
            yield from self._hold(self._home(0.8), dur=1.2, name="B recover")
            if self._last_stats()["zmax"] > 1.6:
                break

    def _mod_C(self):
        up = np.array([0, 0, 1.0])
        for i, d in enumerate([0.15, 0.25, 0.30]):
            self._level("C", i)
            yield from self._hold(self._home(0.6), settle=True, name="C settle")
            yield from self._open(up, self._frac(1.0), d, f"C full {d:.2f}s")
            yield from self._hold(self._home(0.6), dur=1.5, name="C recover")
            if self._last_stats()["zmax"] > 1.55:
                break

    def _mod_D(self):
        self._level("D", 0)
        yield from self._hold(self._home(1.1), settle=True, name="D settle")
        yield from self._bangbang(1.1, 3.0, "D bang-bang")
        yield from self._hold(self._home(1.1), dur=1.5, name="D recover")

    def _mod_E(self):
        up = np.array([0, 0, 1.0])
        for i, d in enumerate([0.15, 0.25]):
            self._level("E", i)
            yield from self._hold(self._home(1.3), settle=True, name="E settle")
            yield from self._open(up, self._t_min, d, f"E cut {d:.2f}s")
            yield from self._hold(self._home(1.3), dur=1.5, name="E recover")
            if self._last_stats()["zmin"] < 0.9:
                break

    def _mod_F(self):
        up = np.array([0, 0, 1.0])
        for i, d in enumerate([0.20, 0.27, 0.33]):
            self._level("F", i)
            yield from self._hold(self._home(1.6), settle=True, name="F settle")
            yield from self._open(up, self._t_min, d, f"F drop {d:.2f}s")
            yield from self._brake_up(0.8, f"F brake {d:.2f}s")
            yield from self._hold(self._home(1.2), dur=1.5, name="F recover")
            if self._last_stats()["zmin"] < 0.8:
                break

    def _mod_G(self):
        c = self._clear[self._dir_name]
        if c < 0.9:
            print(f"[sysid] G skipped: clearance {c:.2f} m < 0.9 m", flush=True)
            return
        for i, deg in enumerate([30, 45]):
            if deg == 45 and c < 1.2:
                break
            self._level("G", i)
            yield from self._hold(self._home(1.0), settle=True, name="G settle")
            z_axis = self._tilted(self._dir, math.radians(deg))
            yield from self._open(z_axis, self._frac(1.0), 0.2, f"G tilt {deg} full")
            yield from self._hold(self._home(1.0), dur=2.0, name="G recover")
            if self._last_stats()["dmax"] > 0.9 * min(self._r_max, c):
                break

    def _mod_H(self):
        for i, (axis, deg, dur) in enumerate([("roll", 10, 0.3), ("roll", 20, 0.25),
                                             ("pitch", 10, 0.3), ("pitch", 20, 0.25)]):
            self._level("H", i)
            yield from self._hold(self._home(1.0), settle=True, name="H settle")
            d = np.array([0.0, -1.0]) if axis == "roll" else np.array([1.0, 0.0])  # roll>0 tilts toward -y
            yaw = self._yaw0
            d = np.array([d[0] * math.cos(yaw) - d[1] * math.sin(yaw), d[0] * math.sin(yaw) + d[1] * math.cos(yaw)])
            t = self._t_hover / math.cos(math.radians(deg))
            yield from self._open(self._tilted(d, math.radians(deg)), t, dur, f"H {axis} +{deg}")
            yield from self._open(self._tilted(-d, math.radians(deg)), t, dur, f"H {axis} -{deg}")
            yield from self._hold(self._home(1.0), dur=1.2, name="H recover")
            if self._last_stats()["dmax"] > 0.8:
                break
        self._level("H", 4)
        for sgn in (1, -1):
            yield from self._hold(self._home(1.0), dur=1.5, yaw=self._yaw0 + sgn * math.radians(30),
                                  name=f"H yaw {'+' if sgn > 0 else '-'}30")
        yield from self._hold(self._home(1.0), dur=1.5, name="H yaw back")

    def _mod_I(self):
        self._level("I", 0)
        d = np.array([-math.sin(self._yaw0), math.cos(self._yaw0)])  # body +y
        t = self._t_hover / math.cos(math.radians(6))
        for k in range(5):
            yield from self._hold(self._home(1.0), dur=0.6, name="I hold")
            yield from self._open(self._tilted(-d, math.radians(6)), t, 0.08, "I pulse +")
            yield from self._open(self._tilted(d, math.radians(6)), t, 0.08, "I pulse -")
        yield from self._hold(self._home(1.0), dur=1.0, name="I recover")

    def _last_stats(self):
        return self._lvl if self._lvl is not None else (self._last() or dict(zmin=9, zmax=-9, dmax=0))

    def _script(self):
        yield None
        try:
            self._level("takeoff", 0)
            yield from self._move(self._home(), speed=0.5, name="takeoff")
            mods = dict(B=self._mod_B, C=self._mod_C, D=self._mod_D, E=self._mod_E, F=self._mod_F,
                        G=self._mod_G, H=self._mod_H, I=self._mod_I)
            n_a = 0
            for m in self._modules:
                if m == "A":
                    n_a += 1
                    yield from self._mod_A("A" if n_a == 1 else "A2")
                elif m in mods:
                    yield from mods[m]()
        except Abort:
            self._recovering = True
            self._level("abort", 0)
            yield from self._hold(self._home(1.0), settle=True, name="abort recover")
            yield from self._mod_A("A2")
        self._end_level()
        self._set("done")
        while True:
            self._finished = True
            yield self._pd(self._home())

    # ---- Controller interface -----------------------------------------------------------------------
    def compute_control(self, obs, info=None):
        self._obs = obs
        why = None if self._recovering else self._violation(obs)
        if why is not None and self._aborted is None:
            self._aborted = f"{self._phase}: {why}"
            print(f"[sysid] ABORT in {self._aborted} -> hover, reference, end", flush=True)
            action = self._gen.throw(Abort())
        else:
            action = self._gen.send(obs)
        if self._lvl is not None:
            p = np.asarray(obs["pos"], float)
            self._lvl["zmin"] = min(self._lvl["zmin"], float(p[2]))
            self._lvl["zmax"] = max(self._lvl["zmax"], float(p[2]))
            self._lvl["dmax"] = max(self._lvl["dmax"], float(np.linalg.norm(p[:2] - self._xy)))
        lg = self._log
        lg["t"].append(self._tick * self._dt)
        lg["wall"].append(time.time())
        for k in ("pos", "vel", "quat", "ang_vel"):
            lg[k].append(np.asarray(obs[k], np.float32).copy())
        lg["action"].append(np.asarray(action, np.float32).copy())
        lg["phase"].append(self._phases.index(self._phase))
        lg["t_hover"].append(self._t_hover)
        self._tick += 1
        return action

    def step_callback(self, action, obs, reward, terminated, truncated, info):
        if terminated or truncated or self._finished:
            self._meta["end"] = "finished" if self._finished else ("terminated" if terminated else "truncated")
            self._save()
        return self._finished

    def episode_callback(self):
        self._save()

    def _save(self):
        if self._saved or self._log_path is None or not self._log["t"]:
            return
        self._saved = True
        try:
            self._end_level()
            self._meta.update(phases=self._phases, levels=self._levels, aborted=self._aborted,
                              t_hover=self._t_hover, end_unix_time=time.time())
            out = {k: np.asarray(v) for k, v in self._log.items()}
            out["meta"] = np.array(json.dumps(self._meta))
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self._log_path, **out)
            print(f"[sysid] saved {self._log_path.name} ({len(out['t'])} steps, {len(out['t']) / self._freq:.0f} s)"
                  + (f", aborted: {self._aborted}" if self._aborted else ""), flush=True)
        except Exception as exc:
            print(f"[sysid] WARNING: saving the log failed: {exc!r}", flush=True)
