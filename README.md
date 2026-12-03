# F1 optimal lap: reinforcement learning at Interlagos

A reinforcement learning agent that learns the fastest lap around Interlagos (São Paulo, 4.309 km) in a 2D Gymnasium simulator. Car parameters and track geometry come from my own laps in F1 25 (UDP telemetry). FastF1 data and TUMFTM track data is also used.

Project for the Data-Driven Deep Learning Innovation Challenge.

## Plan

1. **Phase 1:** the agent controls throttle and brake on a fixed line.
2. **Phase 2:** the agent also controls steering, so it can find a racing line.
3. **Phase 3:** compare the result with real and game laps, plus a small demo app.

A known risk is reward hacking (for example driving a constant speed on the inside line), so the reward and the environment need protections against that.

## Current status

Working:
- Logging and parsing of F1 25 UDP telemetry
- Track model built from my own edge laps (centre line, widths, surface), checked against the TUMFTM racetrack database
- Classical baseline (forward-backward speed profile with a friction circle)
- 2D animation of a lap, and an animation comparing the baseline with a real FastF1 lap

Not done yet:
- Parameters in `params.yaml` are placeholders and still have to be estimated from my game laps
- The Gymnasium environment and the RL agent (PPO/SAC via Stable-Baselines3)

## Folder structure

```
src/        scripts (see below)
notebooks/  exploration (FastF1, game laps, track map)
docs/       project overview and a log of problems and solutions
data/       raw, processed and external data (raw data is not in the repository)
params.yaml car parameters used by the baseline
```

## Scripts, in the order they are used

| Script | What it does |
|---|---|
| `udp_logger.py` | records F1 25 UDP telemetry to a `.bin` file |
| `parse_udp.py` | turns a `.bin` file into tables (position, speed, pedals, wheel surface) |
| `build_track.py` | builds the track centre line and width from a left edge and a right edge lap |
| `surface_map.py` | maps kerbs and grass along the track from wheel surface codes |
| `compare_tumftm.py` | aligns and compares my track with the TUMFTM racetrack database |
| `make_final_track.py` | combines everything into `data/processed/track_final.csv` |
| `baseline.py` | computes the baseline speed profile and lap time |
| `animate_lap.py` | animates one lap with a following camera and speed, throttle and brake |
| `compare_animation.py` | animates the baseline next to a real FastF1 lap |

Install the requirements with `pip install -r requirements.txt`. Each script has a short description at the top.

## Data

The raw telemetry (`data/raw/`) and the FastF1 cache are not included. To run the later scripts you need:
- `data/processed/track_final.csv` (included, made by `make_final_track.py`)
- `data/processed/baseline_profile.csv` (included, made by `baseline.py`)
- for `compare_animation.py`: FastF1 and an F1TV account to download a real lap

## Sources and licences

- [FastF1](https://github.com/theOehrly/Fast-F1) for real lap telemetry
- [TUMFTM racetrack-database](https://github.com/TUMFTM/racetrack-database) (LGPL-3.0) for the track edges used in the comparison and for the track widths
- F1 25 UDP telemetry specification by EA/Codemasters

## Feedback wanted
1. Can you understand what the project does and how it fits together from the README and docs/, without extra explanation?
2. Besides driving a constant speed on the inside line, what other ways can you think of in which the agent could exploit the reward (reward hacking)?
