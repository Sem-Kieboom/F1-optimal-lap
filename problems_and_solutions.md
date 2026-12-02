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
- **Alternatives:** Procrustes or ICP alignment, or matching three manually chosen points (start line and two corners).

