# Contributing to Quanav

Thanks for helping make GNSS-denied navigation cheaper and easier to test.

## Ground rules

- **Every number needs a source.** A sensor parameter, price or claim goes in with a link
  (datasheet, paper, public shop page). If it is a modelling choice, mark it `assumption`.
- **Simulation stays labelled as simulation.** Do not present simulated errors as flight
  performance. Real-flight results need the raw log (or a public link to it) and the exact setup.
- **No secrets or personal data** in code, logs, notebooks or issues. Strip GPS tracks of
  home locations before sharing a log.
- Civil use focus: drones, light aircraft, research and education.

## Dev setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests scripts
pytest
quanav simulate --scenario examples/drone_agro_mapping.toml --runs 3 --out results/dev
```

## Good first contributions

1. **A sensor profile** for your IMU or magnetometer: an `IMUSpec` / `MagSpec` in
   `src/quanav/profiles.py`, with datasheet links and, ideally, `quanav log-summary --fit` output
   from a static log.
2. **A real-map example** built from an EMAG2v3 window (`quanav.maps.load_emag2_csv`) — keep
   the raw CSV out of the repo and document where it came from.
3. **A particle filter** alongside the EKF (multi-modal map matching).
4. **Log readers**: more ArduPilot/PX4 message types (airspeed, baro, attitude).

## Pull requests

Small, focused PRs with a test. CI runs ruff, pytest and a short example on Python 3.11–3.13.
