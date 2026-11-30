"""Parse a raw UDP log (data/raw/*.bin) into one table for the player's car.

Binary layouts follow "F1 25 2026 Season Pack Telemetry Output Structures".
Packet sizes were checked against the spec and your log:
motion 1325, lap data 1399, car telemetry 1448, motion ex 273.

Usage (from the project root):
    python src/parse_udp.py data/raw/session_001.bin
Writes data/processed/session_001.csv
"""
import struct
import sys
from pathlib import Path

import pandas as pd

N_CARS = 24
HEADER = struct.Struct("<HBBBBBQfIIBB")                  # 29 bytes
CAR_MOTION = struct.Struct("<6f9h3f")                    # 54 bytes per car
CAR_TEL = struct.Struct("<HfffBbHBBH4H4B4BB4f4B")        # 59 bytes per car
LAP = struct.Struct("<II" + "HB" * 4 + "fff" + "15B" + "HH" + "B" + "f" + "B")  # 57 bytes per car
MOTION_EX = struct.Struct("<61f")                        # 244 bytes after the header

assert HEADER.size == 29
assert 29 + N_CARS * CAR_MOTION.size == 1325
assert 29 + N_CARS * LAP.size + 2 == 1399
assert 29 + N_CARS * CAR_TEL.size + 3 == 1448
assert 29 + MOTION_EX.size == 273

PACKET_SIZES = {0: 1325, 2: 1399, 6: 1448, 13: 273}      # packet id -> total bytes
WHEELS = ["rl", "rr", "fl", "fr"]                        # order used by the game


def read_records(path):
    """Yield (receive_time, packet_bytes) from the log written by udp_logger.py."""
    with open(path, "rb") as f:
        while True:
            meta = f.read(10)                            # 8 bytes time + 2 bytes length
            if len(meta) < 10:
                return
            t, n = struct.unpack("<dH", meta)
            data = f.read(n)
            if len(data) < n:                            # cut-off last packet
                return
            yield t, data


def parse_file(path):
    motion, tel, lap, mex = [], [], [], []
    for t, d in read_records(path):
        if len(d) < HEADER.size:
            continue
        h = HEADER.unpack_from(d, 0)
        pid, player = h[5], h[10]
        if PACKET_SIZES.get(pid) != len(d) or player >= N_CARS:
            continue
        frame, stime = h[9], h[7]                        # overall frame id, session time

        if pid == 0:
            m = CAR_MOTION.unpack_from(d, 29 + player * CAR_MOTION.size)
            motion.append(dict(
                frame=frame, x=m[0], y=m[1], z=m[2],
                vx=m[3], vy=m[4], vz=m[5],
                g_lat=m[12] / 1000, g_long=m[13] / 1000, g_vert=m[14] / 1000,
                yaw=m[15], pitch=m[16], roll=m[17]))
        elif pid == 6:
            c = CAR_TEL.unpack_from(d, 29 + player * CAR_TEL.size)
            tel.append(dict(
                frame=frame, session_time=stime, recv_time=t,
                speed_kmh=c[0], throttle=c[1], steer=c[2], brake=c[3],
                gear=c[5], rpm=c[6], drs=c[7]))
        elif pid == 2:
            l = LAP.unpack_from(d, 29 + player * LAP.size)
            lap.append(dict(
                frame=frame, last_lap_ms=l[0], cur_lap_ms=l[1],
                lap_distance=l[10], total_distance=l[11],
                lap_num=l[14], sector=l[17], lap_invalid=l[18],
                driver_status=l[25]))
        elif pid == 13:
            x = MOTION_EX.unpack_from(d, 29)
            row = dict(frame=frame, front_wheels_angle=x[42])
            for i, w in enumerate(WHEELS):
                row[f"slip_ratio_{w}"] = x[16 + i]
                row[f"slip_angle_{w}"] = x[20 + i]
                row[f"lat_force_{w}"] = x[24 + i]
                row[f"long_force_{w}"] = x[28 + i]
            mex.append(row)

    def frame_table(rows):
        df = pd.DataFrame(rows)
        return df.drop_duplicates("frame") if len(df) else df

    out = frame_table(tel)
    for part in (frame_table(motion), frame_table(lap), frame_table(mex)):
        if len(part):
            out = out.merge(part, on="frame", how="left")
    return out.sort_values("session_time").reset_index(drop=True)


if __name__ == "__main__":
    src = Path(sys.argv[1])
    df = parse_file(src)
    dst = Path("data/processed") / (src.stem + ".csv")
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)
    print(f"{len(df)} rows -> {dst}")