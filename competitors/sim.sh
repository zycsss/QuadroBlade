#!/usr/bin/env bash
# Run a competitor's controller in the simulator, inside their own checkout.
#   competitors/sim.sh <user> [sim.py args...]
# Examples:
#   competitors/sim.sh k-sss --config level2.toml --n_runs 10 --render False
#   competitors/sim.sh k-sss --config level2.toml --controller skyx_racer.py
#   competitors/sim.sh cAngel18 --config "$PWD/config/level3.toml"   # use OUR track config
# --config without a path means the player's own config/<file>; an absolute path uses that file.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
user=${1:?usage: sim.sh <user> [sim.py args...]}; shift
repo=$here/repos/$user
[[ -d $repo ]] || { echo "no checkout for $user, run competitors/sync.sh first" >&2; exit 1; }

# Python of this project's pixi env (the main checkout's, also when called from a worktree)
root=$(cd "$(git -C "$here" rev-parse --path-format=absolute --git-common-dir)/.." && pwd)
py=${PYTHON:-$root/.pixi/envs/default/bin/python}
[[ -x $py ]] || { echo "python not found at $py (run 'pixi install' or set PYTHON=...)" >&2; exit 1; }

echo ">> $user @ $(git -C "$repo" rev-parse --abbrev-ref HEAD) ($(git -C "$repo" log -1 --format=%h))"
cd "$repo"
# PYTHONPATH makes their lsy_drone_racing package win over ours, so their helper imports resolve
PYTHONPATH=$repo exec "$py" scripts/sim.py "$@"
