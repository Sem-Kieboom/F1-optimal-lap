# Project overview: AI Racing Line components and data

## Goal

A reinforcement learning agent drives the fastest lap in a 2D simulator on Interlagos (São Paulo,Brazil). I compare that lap with a classically calculated ideal lap, the real fastest qualifying lap and my own game laps. The product is an MVP app that animates the lap with speed, throttle and brake, and shows the time differences.

## Components

The project consists of nine separate components that together form one chain.

| # | Component | What it does | Input -> output |
| --- | --- | --- | --- |
| 1 | Logger and parser | Records the F1 25 UDP telemetry and turns it into a table | Game -> .bin -> CSV |
| 2 | FastF1 notebooks | Fetches the fastest qualifying lap and draws the track | FastF1 -> map, speed profile |
| 3 | Track model | Centre line and width at one-metre spacing: distance, curvature, left and right edge | TUMFTM -> track table |
| 4 | Parameter estimation | Braking deceleration, lateral grip, acceleration and drag as a function of speed | Game laps -> params.yaml |
| 5 | Baseline | Classical fastest lap with a forward-backward speed profile | Track model + parameters -> lap time, profile |
| 6 | Gymnasium environment | Point mass with friction circle, reward and penalties against reward hacking | Track model + parameters -> environment |
| 7 | RL agent | Trains with PPO or SAC and is evaluated against the baseline | Environment -> model, lap time |
| 8 | Animation | 2D lap with a following camera, speed, throttle and brake | Lap data + track -> mp4 |
| 9 | Comparison and MVP app | Delta graph of agent, baseline, real lap and my lap, plus the animation | All results -> app |



    TUMFTM (track and width) -> Track model ------+--> Simulator (Gymnasium) -> RL agent --------+
                                                  |                                             |
    Game F1 25 (my laps, UDP) -> Parameters ------+--> Baseline (classical lap) ----------------+
              |                                                                                 |
              +--- my lap ----------------------------------------------------------------+    |
                                                                                          v    v
    FastF1 (real fastest lap) --- real lap -------------------------------------> Comparison and MVP app

The game supplies the parameters and TUMFTM the track. Together they form the simulator and the baseline. At the bottom, the agent, the baseline, my own lap and the real FastF1 lap come together in the comparison and the app.

## Data and sources

The game supplies the parameters and my own laps, FastF1 supplies validation against the real car, and TUMFTM supplies the track. Each source covers something different, so they complement each other.

| Data | Needed for | Source |
| --- | --- | --- |
| At least 10 valid game laps at Interlagos with fixed assists: speed, throttle and brake (0-100%), steering, G-forces, position, lap distance, surface per wheel | Parameters, comparison with my lap, kerbs and track limits | F1 25 UDP telemetry via own logger |
| Fastest qualifying lap at Interlagos 2025: speed, throttle, brake on/off, position, distance | Validation of baseline and agent, map, animation | FastF1 |
| Centre line and track width left and right | Simulator, baseline, animation | TUMFTM racetrack database, São Paulo file (LGPL-3.0) |
| Corner numbers | Labels in the animation | FastF1 circuit information |
| Mass, power, drag | Vehicle model | Public specifications and FIA regulations, marked as estimates |
| Temporary parameters (braking, grip, acceleration) | Running the simulator before the game laps exist | Rough estimate from FastF1, later replaced by game values |