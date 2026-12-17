# Competitor controllers

`./sync.sh` clones each player's fork into `repos/<user>/` and copies only the files in
`lsy_drone_racing/control/` that differ from upstream (plus their `config/*.toml`) into
`controllers/<user>/`. `controllers/<user>/INFO.txt` lists the commit and the controller each level uses.
Change the branch per player in `PLAYERS` inside `sync.sh`, or run e.g. `./sync.sh k-sss=skyx`.
Both folders are git-ignored.

Run a player's controller in the simulator (in their own checkout, with this repo's pixi env):

    competitors/sim.sh k-sss --config level2.toml --n_runs 10 --render False
    competitors/sim.sh k-sss --config level2.toml --controller skyx_racer.py
    competitors/sim.sh cAngel18 --config "$PWD/config/level3.toml"   # our track config

`--config level2.toml` is the player's own `config/level2.toml`; an absolute path uses that file.

## Using them in this repo (sim and real flight)

`./import.sh` copies the race controllers with all files they need into
`lsy_drone_racing/control/competitors/<player>/` and rewrites their imports. Then set in `config/level3.toml`:

    [controller]
    file = "competitors/k_sss/skyx_racer.py"          # or cangel18/mppi_controller.py, xiaolong_li/sysid_controller.py
    [env]
    control_mode = "attitude"                         # all three need attitude mode

and run `pixi run python scripts/sim.py --config level3.toml` (or deploy as usual).
After `./sync.sh`, run `./import.sh` again to refresh the copies.
