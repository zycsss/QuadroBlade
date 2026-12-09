"""Record a real flight in the run-log format that `replay_site` plays back.

`scripts/deploy.py` feeds every control step to a `FlightRecorder` and saves it when the flight
ends, also when it ends in an exception or Ctrl-C. The log holds the same arrays as one written
by `scripts/debug_run.py`, so the replay shows a real flight exactly like a simulated one:

* ``t``, ``pos``, ``vel``, ``quat``, ``ang_vel``, ``speed``, ``acc``, ``n``, ``des``: the flight,
  one row per control step, read at the start of the step. ``t`` is wall-clock time since the first
  step, so a slow step shows up as a gap.
* ``gates_seen``, ``poles_seen``, ``gates_visited``, ``poles_visited``, ``sensor_range``: what the
  controller was allowed to know at each step.
* ``gates_pos``/``gates_quat``/``obstacles_pos`` (the nominal track the controller was given) and
  ``true_gates_pos``/``true_gates_quat``/``true_obstacles_pos`` (where motion capture measured
  them).
* ``gate_sequence``, ``bounds_low``, ``bounds_high``, ``control_mode``, and whatever the controller
  reports through an optional ``diagnostics()`` method.

A ``.json`` summary with the verdict sits next to the ``.npz``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

#: Per-step arrays, and the observation key each is read from.
_OBS_KEYS = {
    "pos": "pos",
    "vel": "vel",
    "quat": "quat",
    "ang_vel": "ang_vel",
    "gates_seen": "gates_pos",
    "poles_seen": "obstacles_pos",
    "gates_visited": "gates_visited",
    "poles_visited": "obstacles_visited",
}


class FlightRecorder:
    """Collect a flight step by step and write it as a replayable run log."""

    def __init__(self, env: Any, config: Any, controller: Any = None):
        """Take the track from the environment after its reset.

        Args:
            env: The unwrapped real race environment, after ``reset``.
            config: The race configuration.
            controller: The controller, for its optional ``diagnostics()`` per step.
        """
        self.config = config
        self.controller = controller
        self.track = {
            "gates_pos": np.array(env.gates.nominal_pos, dtype=float),
            "gates_quat": np.array(env.gates.nominal_quat, dtype=float),
            "obstacles_pos": np.array(env.obstacles.nominal_pos, dtype=float),
            "true_gates_pos": np.array(env.gates.pos, dtype=float),
            "true_gates_quat": np.array(env.gates.quat, dtype=float),
            "true_obstacles_pos": np.array(env.obstacles.pos, dtype=float),
            "gate_sequence": np.array(env.gate_sequence, dtype=int).reshape(-1),
            "bounds_low": np.array(env.pos_limit_low, dtype=float),
            "bounds_high": np.array(env.pos_limit_high, dtype=float),
            "sensor_range": np.array(float(env.sensor_range)),
            "control_mode": np.array(str(config.env.control_mode)),
        }
        self.steps: dict[str, list] = {key: [] for key in ("t", "n", "des", *_OBS_KEYS)}
        self.diagnostics: list[dict[str, float]] = []
        self._t0: float | None = None
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")

    def record(self, obs: dict[str, Any], action: Any):
        """Record one control step: the observation it started from and the command sent."""
        now = time.perf_counter()
        if self._t0 is None:
            self._t0 = now
        self.steps["t"].append(now - self._t0)
        self.steps["n"].append(int(np.asarray(obs["n_gates_passed"])))
        # Copies: the environment hands out views of arrays it keeps updating.
        for name, key in _OBS_KEYS.items():
            self.steps[name].append(np.array(obs[key]))
        self.steps["des"].append(np.array(action, dtype=float).reshape(-1)[:3])
        step_diagnostics = getattr(self.controller, "diagnostics", None)
        if step_diagnostics is not None:
            try:
                self.diagnostics.append(dict(step_diagnostics()))
            except Exception:  # A diagnostic must never take down a real flight: stop asking.
                self.controller = None
                self.diagnostics.clear()

    def arrays(self) -> dict[str, np.ndarray]:
        """The run log's arrays, ready for `numpy.savez_compressed`."""
        steps = self.steps
        arrays = {
            "t": np.array(steps["t"], dtype=float),
            "n": np.array(steps["n"], dtype=int),
            "des": np.array(steps["des"], dtype=float).reshape(-1, 3),
        }
        for name in _OBS_KEYS:
            dtype = bool if name.endswith("visited") else float
            arrays[name] = np.array(steps[name], dtype=dtype)
        for name in ("pos", "vel", "quat", "ang_vel"):
            arrays[name] = arrays[name].reshape(len(arrays["t"]), -1)
        arrays["speed"] = np.linalg.norm(arrays["vel"], axis=1)
        arrays["acc"] = (
            np.gradient(arrays["vel"], arrays["t"], axis=0)
            if len(arrays["t"]) > 1
            else np.zeros((len(arrays["t"]), 3))
        )
        if self.diagnostics and len(self.diagnostics) == len(arrays["t"]):
            for key in self.diagnostics[0]:
                try:
                    arrays[key] = np.array([d[key] for d in self.diagnostics])
                except (KeyError, ValueError):
                    pass
        arrays.update(self.track)
        return arrays

    def save(
        self, out_path: Path, verdict: str, detail: str = "", meta: dict | None = None
    ) -> Path | None:
        """Write the ``.npz`` log and its ``.json`` summary; nothing if no step was recorded.

        Args:
            out_path: Path of the ``.npz``. The summary gets the same name with ``.json``.
            verdict: How the flight ended, shown by the replay next to the title.
            detail: A sentence on why.
            meta: Extra fields for the summary, such as the config and controller.

        Returns:
            The path of the ``.npz``, or None when there was nothing to save.
        """
        if not self.steps["t"]:
            return None
        arrays = self.arrays()
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **arrays)
        n_final = int(arrays["n"][-1])
        summary = {
            **(meta or {}),
            "source": "deploy",
            "started": self.started,
            "verdict": verdict,
            "detail": detail,
            "sim_time": float(arrays["t"][-1]),
            "steps": len(arrays["t"]),
            "n_final": n_final,
            "n_required": len(arrays["gate_sequence"]),
            "speed_max": float(np.max(arrays["speed"])),
            "acc_max": float(np.max(np.linalg.norm(arrays["acc"], axis=1))),
            "arrays": sorted(arrays),
        }
        out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2, default=float))
        return out_path
