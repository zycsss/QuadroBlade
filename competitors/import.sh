#!/usr/bin/env bash
# Copy the competitors' race controllers (with every file they need) into
# lsy_drone_racing/control/competitors/<player>/ and point their imports there.
# Run competitors/sync.sh first to update repos/. Re-running overwrites the copies.
# Use in a config:  [controller] file = "competitors/<player>/<controller>.py"
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dst_root=$here/../lsy_drone_racing/control/competitors
pkg=lsy_drone_racing.control.competitors

copy() {  # copy <player-dir> <repo> <files relative to repo's control/...>
  local name=$1 user=$2 repo=$here/repos/$2; shift 2
  local dst=$dst_root/$name
  rm -rf "$dst"; mkdir -p "$dst"
  for f in "$@"; do cp -R "$repo/lsy_drone_racing/control/$f" "$dst/"; done
  echo "\"\"\"Controller of $user ($(git -C "$repo" rev-parse --abbrev-ref HEAD) @ $(git -C "$repo" log -1 --format=%h)), imported by competitors/import.sh.\"\"\"" > "$dst/__init__.py"
  find "$dst" -name __pycache__ -prune -exec rm -rf {} +
}

mkdir -p "$dst_root"
echo '"""Race controllers of other teams, copied by competitors/import.sh."""' > "$dst_root/__init__.py"

# k-sss: skyx_racer.py + its modules and weights
copy k_sss k-sss skyx_racer.py skyx_policy.py skyx_safety.py skyx_state_estimator.py \
  skyx_racer.npz skyx_racer_r1.npz skyx_racer_r2.npz
sed -i '' "s/from lsy_drone_racing.control import skyx_/from $pkg.k_sss import skyx_/" "$dst_root/k_sss/skyx_racer.py"

# Xiaolong-Li1904: sysid_controller.py (single file); keep its log dir at the repo root
copy xiaolong_li Xiaolong-Li1904 sysid_controller.py
sed -i '' 's/Path(__file__).parents\[2\] \/ "flight_logs"/Path(__file__).parents[4] \/ "flight_logs"/' \
  "$dst_root/xiaolong_li/sysid_controller.py"

# cAngel18: christians_mppi package (mppi_controller.py is the entry point)
copy cangel18 cAngel18 christians_mppi/.
rm -f "$dst_root/cangel18/mppi_template.py"   # standalone template, not used by mppi_controller
for f in "$dst_root"/cangel18/*.py; do
  sed -i '' "s/lsy_drone_racing\.control\.christians_mppi/$pkg.cangel18/g" "$f"
done

echo "imported into $dst_root:"; (cd "$dst_root" && find . -type f ! -name '*.pyc' | sort)
