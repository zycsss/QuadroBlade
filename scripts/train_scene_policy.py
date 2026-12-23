"""Train a racing policy with PPO on random local scenes, never on the track it will be tested on.

Every world flies a generated track from `scripts/solve_scene_library.py`, with the race's gates,
poles, sensor reveal, disturbances, mass and inertia changes, and the rewards of
`scripts/train_race_policy.py`. An episode starts on the floor or anywhere along the guide, and the
last pass ends it once the drone is `FINISH_DEPTH` through the last gate, so the critic is never
read on a state it does not train on. Ending at the crossing itself taught the policy to only just
reach the plane, which a real drone, a little slower than the simulated one, often did not.

The policy that is kept is the one that does best on validation tracks it did not train on. Laps of
level 2 and level 3 are logged as well, but they choose nothing, so that the final test on level 2
says how well the policy carries over.

Example::

    $ pixi run -e gpu python scripts/train_scene_policy.py --train scenes_train.npz \
        --validation scenes_validation.npz --out local_scenes_no_level2.npz
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

import fire
import jax
import jax.numpy as jnp
import optax
from crazyflow.sim import Sim
from crazyflow.sim import functional as F
from crazyflow.sim.pipeline import insert_fn_before
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
from train_path_policy import (  # noqa: E402
    HOVER_RPM,
    Norm,
    forward,
    init_params,
    make_train_step,
    normalize,
    save,
)
from train_race_policy import (  # noqa: E402
    DRONE_RISE,
    DRONE_SHIFT,
    DRONE_TILT,
    GATE_SHIFT,
    GATE_TURN,
    PLATFORM_RADIUS,
    POLE_SHIFT,
    SIM_FREQ,
    SUBSTEPS,
    RaceStats,
    summarize,
    zero_stats,
)

from lsy_drone_racing.envs.race_core import build_dynamics_disturbance_fn  # noqa: E402
from lsy_drone_racing.utils import load_config  # noqa: E402
from lsy_drone_racing.utils.mpcc_bench import MASS  # noqa: E402
from lsy_drone_racing.utils.path_policy import ACT_DIM, SPACING  # noqa: E402
from lsy_drone_racing.utils.race_policy import (  # noqa: E402
    body_center,
    build_track,
    crossed_gate,
    euler_matrix,
    euler_quat,
)
from lsy_drone_racing.utils.scene_policy import (  # noqa: E402
    OBS_DIM,
    GuideLibrary,
    StagedScenarios,
    advance_scene_guide,
    joined_bead,
    load_library,
    load_staged_library,
    scene_action,
    scene_clearances,
    scene_features,
    scene_heading,
    track_library,
)

#: How many places along the guide are tried for a start that touches nothing.
START_TRIES = 3
#: How far past the last gate's plane, along its passing axis, the drone must get before the lap
#: counts as finished in training [m]. The race counts the crossing itself; the margin is for the
#: real drone, which fell short of the plane on slow passes after turning back to the gate.
FINISH_DEPTH = 0.3


class SceneState(NamedTuple):
    """Every world's simulator data, its track and its progress along it."""

    data: Any
    rows: jax.Array
    index: jax.Array
    passed: jax.Array
    prev: jax.Array
    last_pos: jax.Array
    ticks: jax.Array
    gates_pos: jax.Array
    gates_rot: jax.Array
    poles: jax.Array
    seen_gates: jax.Array
    seen_poles: jax.Array
    scenario: jax.Array
    finished: jax.Array
    depth_needed: jax.Array


class _Staged(NamedTuple):
    """`StagedScenarios` on the device, with the rank of every object in its reveal order."""

    gates_pos: jax.Array
    gates_rot: jax.Array
    poles: jax.Array
    order: jax.Array
    rank: jax.Array
    entry: jax.Array
    stages: int


class SceneEnv:
    """Many drones in one simulator, each on a track of a library, as pure functions.

    With ``staged`` scenarios, gates and poles take a scenario's true poses, and a drone flies the
    guide of the stage its reveals have reached: the guide flight plans again at every reveal. With
    ``cfg["replan"]`` false it keeps the stage-0 guide, planned through the layout as reported, for
    the whole episode, while gates and poles are still where they truly are.
    """

    def __init__(
        self, sim: Sim, library: GuideLibrary, cfg: dict, staged: StagedScenarios | None = None
    ):
        """Keep the simulator's functions and put the library on its device."""
        self.sim = sim
        self.n = sim.n_worlds
        self.cfg = cfg
        self.lib = GuideLibrary(
            **{
                k: jnp.asarray(v, jnp.int32 if k in ("crossings", "sequence") else jnp.float32)
                for k, v in library._asdict().items()
            }
        )
        self.nominal_rot = euler_matrix(self.lib.gates_rpy)
        self.staged = None
        if staged is not None:
            order = jnp.asarray(staged.order, jnp.int32)
            self.staged = _Staged(
                gates_pos=jnp.asarray(staged.gates_pos, jnp.float32),
                gates_rot=euler_matrix(jnp.asarray(staged.gates_rpy, jnp.float32)),
                poles=jnp.asarray(staged.poles, jnp.float32),
                order=order,
                rank=jnp.argsort(order, axis=1).astype(jnp.int32),
                entry=jnp.asarray(staged.entry, jnp.int32),
                stages=int(staged.stages),
            )

    def initial(
        self, key: jax.Array, ground: float | None = None, still: bool = False
    ) -> SceneState:
        """Return all worlds at the start of an episode."""
        lib, n = self.lib, self.n
        zeros = jnp.zeros(n, dtype=jnp.int32)
        p = self.sim.data.params
        params = p.replace(
            mass=jnp.broadcast_to(p.mass, (n, 1, 1)),
            J=jnp.broadcast_to(p.J, (n, 1, 3, 3)),
            J_inv=jnp.broadcast_to(p.J_inv, (n, 1, 3, 3)),
        )
        gates, poles = lib.gates_pos.shape[1], lib.poles.shape[1]
        state = SceneState(
            self.sim.data.replace(params=params),
            zeros,
            zeros,
            zeros,
            jnp.zeros((n, ACT_DIM)),
            jnp.zeros((n, 3)),
            zeros,
            jnp.zeros((n, gates, 3)),
            jnp.zeros((n, gates, 3, 3)),
            jnp.zeros((n, poles, 3)),
            jnp.zeros((n, gates), dtype=bool),
            jnp.zeros((n, poles), dtype=bool),
            zeros,
            jnp.zeros(n, dtype=bool),
            jnp.full(n, self.cfg.get("finish_depth", FINISH_DEPTH), dtype=jnp.float32),
        )
        return self.reset(state, jnp.ones(n, dtype=bool), key, ground, still)

    def _start_along_guide(
        self, key: jax.Array, rows: jax.Array, gate_shift: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return a place on the guide, moved with the gates around it, and the passes before it."""
        lib, n = self.lib, self.n
        last_pass = lib.sequence.shape[0] - 1
        k_index, k_noise = jax.random.split(key)
        index = (jax.random.uniform(k_index, (n,)) * lib.crossings[rows, last_pass]).astype(
            jnp.int32
        )
        passed = (lib.crossings[rows] <= index[:, None]).sum(axis=1)
        ahead = jnp.minimum(passed, last_pass)
        behind = jnp.maximum(passed - 1, 0)
        low = lib.crossings[rows, behind]
        span = jnp.maximum(lib.crossings[rows, ahead] - low, 1)
        share = jnp.where(passed > 0, (index - low) / span, 1.0)[:, None]
        worlds = jnp.arange(n)
        bend = share * gate_shift[worlds, lib.sequence[ahead]]
        bend = bend + (1.0 - share) * jnp.where(
            passed[:, None] > 0, gate_shift[worlds, lib.sequence[behind]], 0.0
        )
        noise = self.cfg["start_noise"] * jax.random.normal(k_noise, (n, 3))
        return lib.beads[rows, index] + bend + noise, index, passed

    def _start(
        self, key: jax.Array, rows: jax.Array, gate_shift: jax.Array, scenario: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return a start along the guide, its bead and passes, and the row of the guide to fly.

        With staged scenarios the place is drawn on the stage-0 guide, and the drone flies the guide
        of the stage reached by then, at the same share of its length.
        """
        along, index, passed = self._start_along_guide(key, rows, gate_shift)
        if self.staged is None or not self.cfg.get("replan", True):
            return along, index, passed, rows
        lib = self.lib
        stage = (self.staged.entry[scenario] <= index[:, None]).sum(axis=1)
        moved = rows + stage
        last = lib.sequence.shape[0] - 1
        share = lib.crossings[moved, last] / jnp.maximum(lib.crossings[rows, last], 1)
        mapped = jnp.round(index * share).astype(jnp.int32)
        passed = (lib.crossings[moved] <= mapped[:, None]).sum(axis=1)
        along = along - lib.beads[rows, index] + lib.beads[moved, mapped]
        return along, mapped, passed, moved

    def _stage_rows(self, scenario: jax.Array, seen: jax.Array) -> jax.Array:
        """Return the rows of the stages that reveals ``seen`` reach, counted in reveal order."""
        st = self.staged
        in_order = jnp.take_along_axis(seen, st.order[scenario], axis=1).astype(jnp.int32)
        return scenario * st.stages + jnp.cumprod(in_order, axis=1).sum(axis=1)

    def reached_rows(self, state: SceneState) -> jax.Array:
        """Return the guide flight would fly after replanning at every reveal so far.

        With ``cfg["replan"]`` that is the guide the drone flies. Without it, the drone keeps the
        stage-0 guide, and this is the guide a teacher bends it towards.
        """
        if self.staged is None:
            return state.rows
        seen = jnp.concatenate((state.seen_gates, state.seen_poles), axis=1)
        return self._stage_rows(state.scenario, seen)

    def _follow_reveals(
        self,
        scenario: jax.Array,
        rows: jax.Array,
        index: jax.Array,
        passed: jax.Array,
        pos: jax.Array,
        seen: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Move drones whose reveals reached a new stage onto that stage's guide.

        A stage counts the objects revealed in reveal order without a gap, as flight replans. The
        drone joins the new guide at its nearest bead close to where it was, between its last and
        its next pass.
        """
        new_rows = self._stage_rows(scenario, seen)
        joined = joined_bead(pos, index, passed, new_rows, self.lib)
        return new_rows, jnp.where(new_rows != rows, joined, index)

    def reset(
        self,
        state: SceneState,
        mask: jax.Array,
        key: jax.Array,
        ground: float | None = None,
        still: bool = False,
    ) -> SceneState:
        """Start the masked worlds on a new track, on the ground or along the guide.

        Args:
            state: The current state.
            mask: The worlds to start again.
            key: Random key.
            ground: Share of starts on the ground; the configured share if None.
            still: Start at rest, as the race does, instead of with a random velocity.
        """
        lib, cfg, n = self.lib, self.cfg, self.n
        ground = cfg["ground"] if ground is None else ground
        keys = jax.random.split(key, 14 + START_TRIES)
        data = self.sim._reset(state.data, self.sim.default_data, mask)
        staged = self.staged
        if staged is None:
            rows = jax.random.randint(keys[0], (n,), 0, lib.beads.shape[0])
            scenario = jnp.zeros(n, dtype=jnp.int32)
        else:
            scenario = jax.random.randint(keys[0], (n,), 0, staged.gates_pos.shape[0])
            rows = scenario * staged.stages

        def spread(k: jax.Array, limit: tuple, shape: tuple) -> jax.Array:
            limit = cfg["randomize"] * jnp.asarray(limit)
            return jax.random.uniform(k, (*shape, len(limit)), minval=-limit, maxval=limit)

        gates, count = lib.gates_pos.shape[1], lib.poles.shape[1]
        if staged is None:
            gate_shift = spread(keys[1], GATE_SHIFT, (n, gates))
            gates_pos = lib.gates_pos[rows] + gate_shift
            gates_rot = euler_matrix(lib.gates_rpy[rows] + spread(keys[2], GATE_TURN, (n, gates)))
            poles = lib.poles[rows] + spread(keys[3], POLE_SHIFT, (n, count))
        else:
            # The stage guides already lead through what is known, so the start isn't bent.
            gates_pos, gates_rot = staged.gates_pos[scenario], staged.gates_rot[scenario]
            poles = staged.poles[scenario]
            gate_shift = jnp.zeros_like(gates_pos)

        # A start along the guide must touch nothing, or the episode is over before it begins. One
        # that keeps touching after every try starts on the ground.
        along, index, passed, flown = self._start(keys[14], rows, gate_shift, scenario)
        quat_along = lib.quats[flown, index]
        free = self._free(along, quat_along, gates_pos, gates_rot, poles)
        for i in range(1, START_TRIES):
            a, x, p, f = self._start(keys[14 + i], rows, gate_shift, scenario)
            q = lib.quats[f, x]
            better = ~free & self._free(a, q, gates_pos, gates_rot, poles)
            along = jnp.where(better[:, None], a, along)
            index = jnp.where(better, x, index)
            passed = jnp.where(better, p, passed)
            flown = jnp.where(better, f, flown)
            quat_along = jnp.where(better[:, None], q, quat_along)
            free = free | better

        on_ground = (jax.random.uniform(keys[4], (n,)) < ground) | ~free
        index = jnp.where(on_ground, 0, index)
        passed = jnp.where(on_ground, 0, passed)
        if staged is not None:
            # The stage reached by the start: what the sensor has revealed by then.
            reached = jnp.where(
                on_ground,
                (staged.entry[scenario] <= 0).sum(axis=1),
                (staged.entry[scenario] <= index[:, None]).sum(axis=1),
            )
            replan = self.cfg.get("replan", True)
            flown = jnp.where(on_ground, rows + reached, flown) if replan else rows
        else:
            flown = rows

        shift = spread(keys[5], DRONE_SHIFT, (n,))
        rise = DRONE_RISE * jax.random.uniform(keys[6], (n, 1))
        pos = jnp.where(on_ground[:, None], lib.starts[rows] + jnp.c_[shift, rise], along)

        # Standing on the floor it can only leave upwards.
        limit = cfg["start_vel"]
        velocity = jax.random.uniform(keys[7], (n, 3), minval=-limit, maxval=limit)
        takeoff = velocity * jnp.array([1.0, 1.0, 0.0]) + jnp.array([0.0, 0.0, 1.0]) * jnp.abs(
            velocity
        )
        scale = jax.random.uniform(keys[8], (n,), minval=0.5, maxval=1.0)
        moving = lib.velocities[flown, index] * scale[:, None] + velocity
        vel = jnp.where(on_ground[:, None], takeoff, moving)
        vel = jnp.where(jnp.asarray(still) & on_ground[:, None], 0.0, vel)

        tilt = spread(keys[9], (DRONE_TILT, DRONE_TILT, DRONE_TILT), (n,))
        quat = jnp.where(on_ground[:, None], euler_quat(tilt), quat_along)
        rotor = jnp.where(on_ground, 0.0, HOVER_RPM)
        where = mask[:, None, None]
        s = data.states
        states = s.replace(
            pos=jnp.where(where, pos[:, None], s.pos),
            vel=jnp.where(where, vel[:, None], s.vel),
            quat=jnp.where(where, quat[:, None], s.quat),
            rotor_vel=jnp.where(where, rotor[:, None, None], s.rotor_vel),
        )
        # Mass and inertia as the race changes them: an offset drawn when the episode starts.
        default = self.sim.default_data.params
        dm, dj = cfg["mass_range"], cfg["inertia_range"]
        mass = default.mass + jax.random.uniform(keys[10], (n, 1, 1), minval=-dm, maxval=dm)
        inertia = default.J + jax.random.uniform(keys[11], (n, 1, 3, 3), minval=-dj, maxval=dj)
        params = data.params.replace(
            mass=jnp.where(where, mass, data.params.mass),
            J=jnp.where(where[..., None], inertia, data.params.J),
            J_inv=jnp.where(where[..., None], jnp.linalg.inv(inertia), data.params.J_inv),
        )
        seen_gates, seen_poles = self._in_range(pos, gates_pos, poles)
        if staged is not None:
            # A start along the guide has passed everything its stage knows.
            known = staged.rank[scenario] < reached[:, None]
            seen_gates = seen_gates | known[:, :gates]
            seen_poles = seen_poles | known[:, gates:]
        return SceneState(
            data.replace(states=states, params=params),
            jnp.where(mask, flown, state.rows),
            jnp.where(mask, index, state.index),
            jnp.where(mask, passed, state.passed),
            jnp.where(mask[:, None], 0.0, state.prev),
            jnp.where(mask[:, None], pos, state.last_pos),
            jnp.where(mask, 0, state.ticks),
            jnp.where(where, gates_pos, state.gates_pos),
            jnp.where(mask[:, None, None, None], gates_rot, state.gates_rot),
            jnp.where(where, poles, state.poles),
            jnp.where(mask[:, None], seen_gates, state.seen_gates),
            jnp.where(mask[:, None], seen_poles, state.seen_poles),
            jnp.where(mask, scenario, state.scenario),
            state.finished & ~mask,
            state.depth_needed,
        )

    def _free(
        self,
        pos: jax.Array,
        quat: jax.Array,
        gates_pos: jax.Array,
        gates_rot: jax.Array,
        poles: jax.Array,
    ) -> jax.Array:
        """Return whether drones at these places touch nothing, by the rule that ends an episode."""
        pole_gaps, frames = scene_clearances(
            body_center(pos, quat), gates_pos, gates_rot, poles, self.lib
        )
        margin = self.cfg["hit_margin"]
        return (pole_gaps > margin).all(axis=1) & (frames > margin).all(axis=1)

    def _in_range(
        self, pos: jax.Array, gates_pos: jax.Array, poles: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Return which gates and poles are within sensor range, measured in x and y as the race."""
        limit = self.cfg["sensor_range"]
        gates = jnp.linalg.norm(pos[:, None, :2] - gates_pos[..., :2], axis=-1) < limit
        return gates, jnp.linalg.norm(pos[:, None, :2] - poles[..., :2], axis=-1) < limit

    def shown(self, state: SceneState) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return gates, their rotations and poles as the sensor shows them: true once revealed."""
        lib, rows = self.lib, state.rows
        gates_pos = jnp.where(state.seen_gates[..., None], state.gates_pos, lib.gates_pos[rows])
        gates_rot = jnp.where(
            state.seen_gates[..., None, None], state.gates_rot, self.nominal_rot[rows]
        )
        poles = jnp.where(state.seen_poles[..., None], state.poles, lib.poles[rows])
        return gates_pos, gates_rot, poles

    def observe(self, state: SceneState, bend: Any = None) -> jax.Array:
        """Return the features of every world, with gates and poles as the sensor shows them.

        With a `scene_policy.Bend`, they are those of the bent guide.
        """
        lib = self.lib
        s = state.data.states
        rows = state.rows
        gates_pos, gates_rot, poles = self.shown(state)
        return scene_features(
            s.pos[:, 0],
            s.vel[:, 0],
            s.quat[:, 0],
            s.ang_vel[:, 0],
            state.prev,
            state.index,
            state.passed,
            rows,
            gates_pos,
            gates_rot,
            poles,
            lib,
            bend,
        )

    def step(self, state: SceneState, u: jax.Array, bend: Any = None) -> tuple:
        """Advance one control step, with output ``u`` in the frame of the guide, or of its bend.

        Returns:
            The new state, the reward, terminated (crash or finish), truncated and the statistics of
            this step.
        """
        cfg, lib = self.cfg, self.lib
        u = jnp.clip(u, -1.0, 1.0)
        c, s = scene_heading(state.index, state.rows, lib, bend)
        action = scene_action(u, c, s)
        data = F.attitude_control(state.data, action[:, None])
        data = self.sim._step(data, n_steps=SUBSTEPS)
        pos, quat = data.states.pos[:, 0], data.states.quat[:, 0]

        target = jnp.minimum(state.passed, lib.sequence.shape[0] - 1)
        gate = lib.sequence[target]
        worlds = jnp.arange(self.n)
        gate_pos = state.gates_pos[worlds, gate]
        crossed = crossed_gate(
            state.last_pos, pos, gate_pos, state.gates_rot[worlds, gate], lib.directions[target]
        )
        passed = state.passed + crossed
        closer = jnp.linalg.norm(state.last_pos - gate_pos, axis=1)
        closer = closer - jnp.linalg.norm(pos - gate_pos, axis=1)
        # Once the last gate is passed, getting closer means getting further through it.
        count = lib.sequence.shape[0]
        axis = state.gates_rot[worlds, gate][:, :, 0] * lib.directions[target][:, None]
        depth = jnp.sum((pos - gate_pos) * axis, axis=1)
        last_depth = jnp.sum((state.last_pos - gate_pos) * axis, axis=1)
        through = state.passed >= count
        closer = jnp.where(through, depth - last_depth, closer)
        index, guide_error = advance_scene_guide(pos, state.index, passed, state.rows, lib)
        progress = (index - state.index) * SPACING
        finished = (passed >= count) & (depth >= state.depth_needed)

        poles, frames = scene_clearances(
            body_center(pos, quat), state.gates_pos, state.gates_rot, state.poles, lib
        )
        hit_pole = (poles <= cfg["hit_margin"]).any(axis=1)
        hit_gate = (frames <= cfg["hit_margin"]).any(axis=1)
        start = lib.starts[state.rows]
        away = jnp.linalg.norm(pos[:, :2] - start[:, :2], axis=1) > PLATFORM_RADIUS
        out = (
            (pos > lib.pos_high).any(axis=1)
            | (pos[:, :2] < lib.pos_low[:2]).any(axis=1)
            | ((pos[:, 2] <= 0.0) & away)
        )
        speed = jnp.linalg.norm(data.states.vel[:, 0], axis=1)
        z_up = 1.0 - 2.0 * (quat[:, 0] ** 2 + quat[:, 1] ** 2)
        tipped = z_up < jnp.cos(1.5)
        crashed = hit_pole | hit_gate | out | tipped | ~jnp.isfinite(pos).all(axis=1)

        change = jnp.sum((u - state.prev) ** 2, axis=1)
        nearby = jnp.exp(-cfg["obstacle_scale"] * poles).sum(axis=1)
        nearby = nearby + jnp.exp(-cfg["obstacle_scale"] * frames).sum(axis=1)
        reward = (
            cfg["closer"] * closer
            + cfg["progress"] * progress
            + cfg["gate"] * crossed
            + cfg["finish"] * finished
            - cfg["obstacle"] * nearby
            - cfg["smooth"] * change
            - cfg["tick"]
            - cfg["slow"] * jnp.maximum(1.0 - speed / cfg["slow_speed"], 0.0)
        )
        reward = jnp.nan_to_num(jnp.where(crashed, reward - cfg["crash"], reward))

        ticks = state.ticks + 1
        terminated = crashed | finished
        truncated = (ticks >= cfg["episode_ticks"]) & ~terminated
        ended = terminated | truncated
        stats = RaceStats(
            episodes=ended.sum(),
            ticks=(ticks * ended).sum(),
            hit_pole=hit_pole.sum(),
            hit_gate=(hit_gate & ~hit_pole).sum(),
            out=(out & ~hit_pole & ~hit_gate).sum(),
            tipped=(tipped & ~hit_pole & ~hit_gate & ~out).sum(),
            finished=(finished & ~crashed).sum(),
            gates=crossed.sum(),
            commanded=action[:, 3].mean() / MASS,
            reward=reward.mean(),
            gap=jnp.minimum(poles.min(axis=1), frames.min(axis=1)).mean(),
            guide=guide_error.mean(),
            samples=jnp.ones(()),
        )
        gates_now, poles_now = self._in_range(pos, state.gates_pos, state.poles)
        seen_gates, seen_poles = state.seen_gates | gates_now, state.seen_poles | poles_now
        rows = state.rows
        if self.staged is not None and self.cfg.get("replan", True):
            seen = jnp.concatenate((seen_gates, seen_poles), axis=1)
            rows, index = self._follow_reveals(state.scenario, rows, index, passed, pos, seen)
        new = state._replace(
            data=data,
            rows=rows,
            index=index,
            passed=passed,
            prev=u,
            last_pos=pos,
            ticks=ticks,
            seen_gates=seen_gates,
            seen_poles=seen_poles,
            finished=finished,
        )
        return new, reward, terminated, truncated, stats


def make_lap_check(env: SceneEnv, ticks: int) -> Any:
    """Return a compiled lap from the ground at rest in every world, with no action noise."""

    def lap(params: dict, norm: Norm, key: jax.Array) -> dict:
        state = env.initial(key, ground=1.0, still=True)

        def tick(carry: tuple, step: jax.Array) -> tuple:
            state, gone, finish_time, gates, least = carry
            x = normalize(env.observe(state), norm)
            state, _, term, trunc, _ = env.step(state, forward(params["actor"], x))
            s = state.data.states
            poles, frames = scene_clearances(
                body_center(s.pos[:, 0], s.quat[:, 0]),
                state.gates_pos,
                state.gates_rot,
                state.poles,
                env.lib,
            )
            gap = jnp.minimum(poles.min(axis=1), frames.min(axis=1))
            least = jnp.where(gone, least, jnp.minimum(least, gap))
            finish_time = jnp.where(state.finished & ~gone, (step + 1) / 50.0, finish_time)
            gates = jnp.where(gone, gates, state.passed)
            gone = gone | term | trunc
            return (state, gone, finish_time, gates, least), None

        zeros = jnp.zeros(env.n)
        start = (state, jnp.zeros(env.n, dtype=bool), zeros, zeros.astype(jnp.int32), zeros + 9.0)
        (_, _, finish_time, gates, least), _ = jax.lax.scan(tick, start, jnp.arange(ticks))
        finished = finish_time > 0
        laps = jnp.maximum(finished.sum(), 1)
        return {
            "finish": finished.mean(),
            "time": jnp.sum(finish_time) / laps,
            "gates": gates.mean(),
            "clearance": jnp.sum(jnp.where(finished, least, 0.0)) / laps,
        }

    return jax.jit(lap)


#: Reward settings of the three policies always trained side by side; see `main`'s ``style``.
STYLES = {
    "speed_first": dict(crash=20.0, hit_margin=0.02, obstacle=0.0, obstacle_scale=1.0, tick=0.2),
    "middle_ground": dict(
        crash=20.0, hit_margin=0.03, obstacle=0.02, obstacle_scale=1.0, tick=0.05
    ),
    "safety_first": dict(crash=60.0, hit_margin=0.05, obstacle=0.05, obstacle_scale=3.0, tick=0.05),
}


def style_score(style: str, lap: dict) -> float:
    """Return how a style ranks a validation lap check: higher is kept.

    ``speed_first`` ranks by lap time once 70% finish, ``middle_ground`` by finishing and then time,
    and ``safety_first`` by finishing and then the smallest clearance of its finished laps.
    """
    finish, seconds = lap["finish"], lap["time"] if lap["finish"] > 0 else 30.0
    if style == "speed_first":
        return 10.0 * finish + (100.0 - seconds if finish >= 0.7 else 0.0)
    if style == "safety_first":
        return 100.0 * finish + 10.0 * lap["clearance"] + lap["gates"]
    # Finishing comes first, then the time: 1% more finishes outweighs 0.1 s.
    return 10.0 * finish - seconds + lap["gates"]


def main(
    train: str,
    validation: str,
    level3: str | None = None,
    out: str = "scene_policy.npz",
    staged: bool = False,
    style: str = "middle_ground",
    iterations: int = 6000,
    worlds: int = 8192,
    horizon: int = 32,
    epochs: int = 5,
    minibatches: int = 4,
    lr: float = 3e-4,
    gamma: float = 0.99,
    lam: float = 0.95,
    clip: float = 0.2,
    ent: float = 0.0,
    seed: int = 0,
    eval_every: int = 200,
    closer: float = 10.0,
    progress: float = 0.0,
    gate: float = 20.0,
    finish: float = 50.0,
    finish_depth: float = FINISH_DEPTH,
    finish_ramp: int = 3000,
    crash: float = 20.0,
    hit_margin: float = 0.03,
    obstacle: float = 0.02,
    obstacle_scale: float = 1.0,
    smooth: float = 0.02,
    tick: float = 0.05,
    slow: float = 0.1,
    slow_speed: float = 2.0,
    ground: float = 0.25,
    randomize: float = 1.0,
    start_vel: float = 0.5,
    start_noise: float = 0.05,
    episode_ticks: int = 500,
    log_std_min: float = -2.3,
    hidden: tuple[int, ...] = (64, 64),
    critic_hidden: tuple[int, ...] = (256, 256, 256),
    mass_range: float = 0.005,
    inertia_range: float = 1e-6,
    force_range: float = 0.1,
    device: str = "gpu",
):
    """Train on generated tracks and keep the policy that does best on validation tracks.

    Args:
        train: Library of training tracks, or ``level2`` to train on that track alone.
        validation: Library of validation tracks, which choose the policy that is kept.
        level3: Library of level 3 tracks, flown and logged only.
        out: Where to write the best policy.
        staged: ``train`` and ``validation`` are written by `scripts/solve_staged_library.py`: gates
            and poles take each scenario's true poses, and the guide is replanned at every reveal,
            as `RLScene` does with ``replan_on_reveal``. ``randomize`` is then not used.
        style: ``speed_first``, ``middle_ground`` or ``safety_first``. Sets ``crash``,
            ``hit_margin``, ``obstacle``, ``obstacle_scale`` and ``tick`` from `STYLES`, and how the
            kept policy is chosen (`style_score`).
        iterations: PPO iterations.
        worlds: Simulated drones.
        horizon: Control steps per iteration.
        epochs: Passes over each rollout.
        minibatches: Minibatches per pass.
        lr: Learning rate.
        gamma: Discount.
        lam: GAE parameter.
        clip: PPO clip.
        ent: Entropy bonus.
        seed: Random seed.
        eval_every: Iterations between lap checks.
        closer: Reward per metre of getting closer to the next gate.
        progress: Reward per metre along the guide, which leads around what stands in the way.
        gate: Reward for passing a gate.
        finish: Reward for the last pass, paid once the drone is ``finish_depth`` through it.
        finish_depth: How far past the last gate's plane a lap is finished [m].
        finish_ramp: Iterations over which the depth training asks for grows from 0 to
            ``finish_depth``. Asked for from the start, it is rarely reached early on, and the
            policy learned to hover instead. Lap checks always ask for all of it.
        crash: Penalty for a crash.
        hit_margin: Clearance below which something counts as hit [m].
        obstacle: Weight of the penalty ``sum(exp(-obstacle_scale * d))`` over poles and gates.
        obstacle_scale: How quickly that penalty fades with distance [1/m].
        smooth: Penalty on the change of the action.
        tick: Cost per control step.
        slow: Cost per control step of standing still, fading to nothing at `slow_speed`.
        slow_speed: Speed from which flying costs nothing extra [m/s].
        ground: Share of episodes that start on the ground rather than along the guide.
        randomize: Size of the shifts to gates, poles and the start, as a share of level 2's.
        start_vel: Largest random velocity per axis at the start of an episode [m/s].
        start_noise: Standard deviation of the position of a start along the guide [m].
        episode_ticks: Control steps per episode.
        log_std_min: Floor on the log of the action noise.
        hidden: Hidden layers of the policy.
        critic_hidden: Hidden layers of the critic.
        mass_range: Largest mass offset of an episode [kg]; the default is level 2's.
        inertia_range: Largest offset of each inertia entry [kg m^2]; the default is level 2's.
        force_range: Largest random force per axis at each simulator step [N]; the race's default.
        device: Device to train on.
    """
    race = load_config(Path(__file__).parents[1] / "config" / "level2.toml")
    # Only the order of the gates, their boxes and the limits of level 2 go into training.
    reference = build_track(race.env.track)
    rpy = Rotation.from_matrix(reference.gates_rot).as_euler("xyz")
    # Training on level 2 itself is only a check of the inputs and for fine-tuning: it says nothing
    # about other tracks.
    level2 = track_library(reference, rpy)
    if style not in STYLES:
        raise ValueError(f"style must be one of {tuple(STYLES)}")
    scenarios = {}
    if staged:
        libraries = {}
        for name, files in (("train", train), ("validation", validation)):
            libraries[name], scenarios[name] = load_staged_library(files, reference)
            print(f"{name}: {scenarios[name].gates_pos.shape[0]} shifted scenarios", flush=True)
        libraries["level2"] = level2
    else:
        libraries = {
            "train": level2 if train == "level2" else load_library(train, reference),
            "validation": load_library(validation, reference),
            "level2": level2,
        }
    if level3:
        libraries["level3"] = load_library(level3, reference)
    for name, lib in libraries.items():
        print(f"{name}: {lib.beads.shape[0]} tracks, {lib.beads.shape[1]} beads", flush=True)
    weights = (
        dict(
            crash=crash,
            hit_margin=hit_margin,
            obstacle=obstacle,
            obstacle_scale=obstacle_scale,
            tick=tick,
        )
        | STYLES[style]
    )
    print(f"style {style}: {weights}", flush=True)
    cfg = dict(
        closer=closer,
        progress=progress,
        gate=gate,
        finish=finish,
        finish_depth=finish_depth,
        crash=weights["crash"],
        hit_margin=weights["hit_margin"],
        obstacle=weights["obstacle"],
        obstacle_scale=weights["obstacle_scale"],
        smooth=smooth,
        tick=weights["tick"],
        slow=slow,
        slow_speed=slow_speed,
        ground=ground,
        randomize=randomize,
        start_vel=start_vel,
        sensor_range=float(race.env.sensor_range),
        start_noise=start_noise,
        episode_ticks=episode_ticks,
        mass_range=mass_range,
        inertia_range=inertia_range,
    )
    t0 = time.time()
    best = -1e9
    log = []
    yaw_max = 0.0
    with jax.default_device(jax.devices(device)[0]):
        sim = Sim(
            n_worlds=worlds,
            n_drones=1,
            drone=race.sim.drone,
            control="attitude",
            dynamics=race.sim.dynamics,
            freq=SIM_FREQ,
            attitude_freq=SIM_FREQ,
            device=device,
        )
        if force_range > 0.0:

            def push(key: jax.Array, shape: tuple) -> jax.Array:
                return jax.random.uniform(key, shape, minval=-force_range, maxval=force_range)

            insert_fn_before(sim.step_pipeline, "integration", build_dynamics_disturbance_fn(push))
            sim.build_step_fn()
        envs = {
            name: SceneEnv(sim, lib, cfg, scenarios.get(name)) for name, lib in libraries.items()
        }
        env = envs["train"]
        checks = {n: make_lap_check(e, 1000) for n, e in envs.items() if n != "train"}
        key = jax.random.PRNGKey(seed)
        key, init, start = jax.random.split(key, 3)
        params = init_params(init, tuple(hidden), tuple(critic_hidden), OBS_DIM)
        tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr, eps=1e-5))
        opt = tx.init(params)
        norm = Norm(jnp.zeros(OBS_DIM), jnp.ones(OBS_DIM), jnp.array(1e-4))
        state = env.initial(start)
        stats = zero_stats()
        train_step = make_train_step(
            env, tx, horizon, epochs, minibatches, gamma, lam, clip, ent, log_std_min
        )
        timer, done_since = time.time(), 0
        for it in range(iterations + 1):
            ramp = min(it / finish_ramp, 1.0) if finish_ramp > 0 else 1.0
            depth = jnp.full(worlds, finish_depth * ramp, dtype=jnp.float32)
            state = state._replace(depth_needed=depth)
            params, opt, norm, state, stats, key = train_step(params, opt, norm, state, stats, key)
            done_since += 1
            if it % eval_every != 0:
                continue
            jax.block_until_ready(params)
            rate = done_since * worlds * horizon / (time.time() - timer)
            ep = summarize(stats)
            stats = zero_stats()
            laps = {}
            for name, check in checks.items():
                key, sub = jax.random.split(key)
                laps[name] = {
                    k: float(v) for k, v in jax.device_get(check(params, norm, sub)).items()
                }
            val = laps["validation"]
            score = style_score(style, val)
            kept = score > best
            save(params, norm, out + ".last.npz", yaw_max)
            if kept:
                best = score
                save(params, norm, out, yaw_max)
            std = float(jnp.exp(jnp.maximum(params["log_std"], log_std_min)).mean())
            log.append(
                dict(
                    it=it,
                    secs=round(time.time() - t0),
                    rate=rate,
                    std=std,
                    score=score,
                    laps=laps,
                    episodes=ep,
                )
            )
            Path(out + ".log.json").write_text(json.dumps(log))
            text = " ".join(
                f"{n} {v['finish'] * 100:5.1f}% {v['gates']:.2f}g {v['time']:.2f}s"
                f" {v['clearance'] * 100:.1f}cm"
                for n, v in laps.items()
            )
            print(
                f"it {it:5} {log[-1]['secs']:5}s {rate / 1e6:4.1f}M/s rew {ep['reward']:+7.3f}"
                f" ep {ep['length']:5.1f} pole {ep['hit_pole'] * 100:3.0f} gate"
                f" {ep['hit_gate'] * 100:3.0f} out {ep['out'] * 100:3.0f}"
                f" tip {ep['tipped'] * 100:3.0f} fin {ep['finished'] * 100:3.0f}%"
                f" std {std:.2f} | {text}{' *' if kept else ''}",
                flush=True,
            )
            timer, done_since = time.time(), 0


if __name__ == "__main__":
    fire.Fire(main)
