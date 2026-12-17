#!/usr/bin/env bash
# Clone/update each competitor's fork and gather their own controller files.
#   repos/<user>/        full checkout (needed to run: helpers, checkpoints, configs)
#   controllers/<user>/  only files in lsy_drone_racing/control/ that differ from upstream,
#                        plus their config/*.toml — for quick reading and diffing
# Usage: competitors/sync.sh            (all players, branch from PLAYERS below)
#        competitors/sync.sh k-sss=skyx (one player, override branch)
set -euo pipefail
cd "$(dirname "$0")"

UPSTREAM=https://github.com/learnsyslab/lsy_drone_racing.git
# user=branch ; newest active branch of each player (checked 2026-12-17)
PLAYERS=(
  Xiaolong-Li1904=main
  cAngel18=christians_basic_mppi
  k-sss=skyx
  handiener=rl_multi_sy
)
[[ $# -gt 0 ]] && PLAYERS=("$@")

mkdir -p repos controllers
if [[ ! -d repos/_upstream ]]; then
  git clone -q --depth 1 "$UPSTREAM" repos/_upstream
else
  git -C repos/_upstream pull -q --ff-only
fi
base=repos/_upstream/lsy_drone_racing/control

for entry in "${PLAYERS[@]}"; do
  user=${entry%%=*}; branch=${entry#*=}
  repo=repos/$user
  echo "== $user ($branch)"
  if [[ ! -d $repo ]]; then
    git clone -q --depth 1 --no-single-branch "https://github.com/$user/lsy_drone_racing.git" "$repo"
  fi
  git -C "$repo" fetch -q --depth 1 origin "$branch"
  git -C "$repo" checkout -q -B "$branch" FETCH_HEAD

  out=controllers/$user
  rm -rf "$out"; mkdir -p "$out/control" "$out/config"
  ctrl=$repo/lsy_drone_racing/control
  # copy files/dirs that are new or changed compared with upstream
  (cd "$ctrl" && find . -mindepth 1 -maxdepth 1 ! -name __pycache__) | while read -r f; do
    f=${f#./}
    if [[ ! -e $base/$f ]] || ! diff -rq "$ctrl/$f" "$base/$f" >/dev/null 2>&1; then
      cp -R "$ctrl/$f" "$out/control/"
    fi
  done
  cp "$repo"/config/*.toml "$out/config/" 2>/dev/null || true
  {
    echo "repo:   https://github.com/$user/lsy_drone_racing/tree/$branch"
    echo "commit: $(git -C "$repo" log -1 --format='%h %ci %s')"
    for t in "$repo"/config/level*.toml; do
      echo "$(basename "$t"): $(grep -A3 '^\[controller\]' "$t" | grep -m1 '^file' | sed 's/#.*//')"
    done
  } > "$out/INFO.txt"
  cat "$out/INFO.txt"; ls "$out/control"
done
