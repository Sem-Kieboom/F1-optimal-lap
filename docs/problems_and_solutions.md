# Problems and solutions: AI Racing Line

A log of problems I ran into, how I solved them, and what else could work.
## Solved problems

### 1. FastF1: data does not load
- **Cause:** FastF1 3.9 and later needs an F1TV Access login to download timing data.
- **Solution:** Log in to F1TV. Thankfully i have an account there. 
- **Alternatives:** Looking for other public F1 data.

### 2. Reading the F1 25 telemetry format (2026 Season Pack)
- **Cause:** The packet format changed with the 2026 pack (header format 2026, up to 24 cars), so older parsers do not fit.
- **Solution:** I Wrote my own parser from the official spec and checked the offsets. The speed in the telemetry packet and the speed derived from the motion velocities agree within about 0.34 km/h. Asserts on packet sizes catch layout mistakes.
- **Alternatives:** Use community parsers and check whether they support the 2026 format.

### 3. Bad lap plots: straight lines and a lap with only 120 m
- **Cause:** Samples with a negative or reset lap distance (standing still before the start, start of the next lap) ended up in the lap.
- **Solution:** Filter on `lap_distance >= 0` and check each lap with a stats table (start, end, number of samples, invalid flag) before plotting.
- **Alternatives:** Split laps on the lap counter plus a minimum distance.

### 4. Animation looks shaky
- **Cause:** FastF1 gives only about 4 to 5 samples per second with 2 to 3 m position noise. A higher frame rate only adds interpolated frames.
- **Solution:** Smooth interpolation, smoothing of the position and heading, and a separate, stronger smoothing for the camera.
- **Alternatives:** A larger view window, or use game data, which has 30 to 60 samples per second and no satellite noise.

### 5. Animation is not accurate 
- **Cause:** Because of the 5 samples per second from FastF1 and the smoothing, the car seems to drive on the grass or leave the track entirely (See interlagos_test.mp4). Also the track data from TUMFTM isnt entirely accurate. 
- **Solution:** Lower the smoothing on the animation from FastF1 data, accuracy is more important than making it look nice. For the track layout, drive 2 slow laps on the edge of the track in the game to gather data of what surface is there (Drivers avoid grass/gravel, but do drive over runof areas if there is tarmac) and how wide the track really is. This also makes the animation more accurate (in terms of layout like grass/kerbs).

### 6. FastF1, TUMFTM and the game use different coordinate systems
- **Cause:** All three use local metres with their own origin, rotation and sometimes mirroring.
- **Solution:** Search the rotation and mirroring that minimise the mean distance to the driven line, refine the shift with nearest neighbour matching, and check the remaining distance (a few metres means a good fit).
- **Alternatives:** Matching three manually chosen points (start line and two corners).

### 7. Right edge lap collapses to a few metres (lap distance glitch)
- **Symptom:** The track width came out between 60 and 700 m, and the right edge moved only 55 m in a whole lap.
- **First idea (wrong):** the game scales the track up. The left edge was 4241 m long (official length is 4309 m), so the scale was right.
- **Cause:** At the start of the right lap the lap distance counter kept an old, high value for a longer stretch.
- **Solution:** keep only the longest non decreasing run of `lap_distance`, and compare the path length of each edge with the lap distance. The script warns when an edge is far too short.
- **Alternatives:** Build my own distance by integrating speed, or match the left and right laps by nearest point instead of by lap distance.

### 8. The track appears mirrored
- **Cause:** The game uses a left handed coordinate system, so a plot shows a mirror image. The lap ran clockwise in the plot, while Interlagos is driven anti clockwise.
- **Solution:** Check whether the left edge lap lies to the left of the right edge lap. If not, flip z. The result is saved as `z_flipped` and reused by the surface map. After the flip, a positive curvature means a left turn.
- **Alternatives:** Flip x instead, or only mirror the plot. Mirroring only the plot would still turn left corners into right corners in the animation and the simulator.

### 9. The surface type per wheel was not in the parsed data
- **Cause:** The parser skipped the last four bytes of each car record in the telemetry packet.
- **Solution:** add `surf_rl`, `surf_rr`, `surf_fl` and `surf_fr` and reparse the .bin files. This meant i didnt have to drive new laps to get the data needed.

### 10. Adding the surface to the final track table
- **Problem:** The surface is only known in a strip next to the line, and not every point has measurements.
- **Solution:** `make_final_track.py` adds `kerb_*`, `grass_*` and `surf_known_*` columns per side. Only wheel measurements at or beyond the edge count, so wheels on the track do not create kerbs that are not there.
- **Alternatives:** Leave the surface out, but this makes it so its less accurate.

### 11. No dry 2026 reference lap for the baseline comparison
- **Problem:** I wanted to compare the baseline with the fastest 2026 lap, but the 2026 São Paulo qualifying was wet (pole 1:27.470) and the race had mixed conditions. A wet lap or a lap on intermediates says nothing about a dry grip baseline.
- **Solution:** Use the fastest dry lap of the 2026 weekend instead: Antonelli in FP2 (1:10.763, dry). The loader filters on slick compounds, no pit in/out lap and green flag track status, and has a `--driver` and `--session` option to pick the lap.
- **Alternatives:** 2025 dry qualifying (pole 1:09.5), but that is a different car generation. Or the fastest dry race lap of 2026, which carries more fuel and tyre wear so its also not really accurate.

### 12. Baseline and real lap are not comparable in absolute time
- **Problem:** The baseline lap time will not match the real lap, even when the animation looks right.
- **Cause:** The baseline uses placeholder parameters, follows the centre line instead of a racing line, and models a point mass with constant grip. The real lap comes from a different car, with its own fuel load, tyres and track conditions. FastF1 data is also inaccurate (about 4 Hz, 2–3 m position noise, boolean brake).
- **Solution:** Compare the shape of the profile (braking points, corner speeds, where time is lost) and not the exact lap time. Replace the placeholder parameters with values estimated from my own game laps. The racing line is a possible improvement later.
- **Alternatives:** Tune the parameters to match the real lap time.

### 27. Second car falls out of view in the comparison animation
- **Problem:** The camera followed the real car with a fixed zoom, so the baseline car left the frame as soon as the gap was more than about a second.
- **Solution:** The camera is centred between both cars and the zoom adapts to the distance between them (`window` as minimum, `window_max` as maximum).
- **Alternatives:** A larger fixed `window` (cars become tiny), or a split screen with one camera per car.