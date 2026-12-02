import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

STEP = 1.0                  
SIGMA_CENTRE = 4.0          
SIGMA_EDGE = 3.0            
SIGMA_WIDTH = 8.0           


def pick_lap(df, name):
    """Choose the lap that (almost) covers the entire track, preferably valid."""
    d = df[df.lap_distance >= 0]
    stats = d.groupby("lap_num").agg(
        start=("lap_distance", "min"), end=("lap_distance", "max"),
        n=("lap_distance", "size"), invalid=("lap_invalid", "max"))
    stats["span"] = stats.end - stats.start
    print(f"\n{name}: laps in the file\n{stats.round(0).to_string()}")
    full = stats[stats.span >= 0.95 * stats.span.max()]
    valid = full[full.invalid == 0]
    if valid.empty:
        print(f"  WARNING: no valid full lap in {name}; using the longest.")
        lap_num = full.span.idxmax()
    else:
        lap_num = valid.span.idxmax()
    print(f"  selected: lap {lap_num}")
    return d[d.lap_num == lap_num].sort_values("frame") if "frame" in d else d[d.lap_num == lap_num]


def longest_nondecreasing(a):
    """Indices of the longest nondecreasing sequence: the true distance progression,
    even if the counter remained at an old value for a while at the start or end."""
    from bisect import bisect_right
    tails, tails_idx, prev = [], [], [-1] * len(a)
    for i, v in enumerate(a):
        j = bisect_right(tails, v)
        if j == len(tails):
            tails.append(v); tails_idx.append(i)
        else:
            tails[j] = v; tails_idx[j] = i
        prev[i] = tails_idx[j - 1] if j > 0 else -1
    out, k = [], tails_idx[-1]
    while k != -1:
        out.append(k); k = prev[k]
    return out[::-1]


def clean_lap(lap, name):
    """Remove samples without position data and invalid lap_distance values."""
    lap = lap.dropna(subset=["x", "z", "lap_distance"]).copy()
    order = "session_time" if "session_time" in lap else ("frame" if "frame" in lap else None)
    if order:
        lap = lap.sort_values(order)
    keep = longest_nondecreasing(lap.lap_distance.to_numpy(float))
    removed = len(lap) - len(keep)
    print(f"  {name}: removed {removed} of {len(lap)} samples (invalid lap_distance)")
    if removed > 0.1 * len(lap):
        print(f"  WARNING: many samples removed at {name}; inspect lap_distance progression in this file.")
    return lap.iloc[keep]


def to_grid(lap, grid):
    s = np.maximum.accumulate(lap.lap_distance.to_numpy(float))
    s, idx = np.unique(s, return_index=True)
    x = lap.x.to_numpy(float)[idx]
    z = lap.z.to_numpy(float)[idx]
    return np.c_[np.interp(grid, s, x), np.interp(grid, s, z)]


def main(left_csv, right_csv, out_csv, out_png):
    L_df, R_df = pd.read_csv(left_csv), pd.read_csv(right_csv)
    lapL, lapR = pick_lap(L_df, "left"), pick_lap(R_df, "right")
    print("\nCleaning:")
    lapL, lapR = clean_lap(lapL, "left"), clean_lap(lapR, "right")

    lo = max(lapL.lap_distance.min(), lapR.lap_distance.min())
    hi = min(lapL.lap_distance.max(), lapR.lap_distance.max())
    grid = np.arange(np.ceil(lo), np.floor(hi), STEP)
    L, R = to_grid(lapL, grid), to_grid(lapR, grid)

    T0 = np.gradient((L + R) / 2, axis=0)
    n0 = np.c_[-T0[:, 1], T0[:, 0]]                         
    flipped = bool(np.median(((L - R) * n0).sum(axis=1)) < 0)
    if flipped:
        L = L * [1, -1]; R = R * [1, -1]
        print("\nSystem mirrored (z -> -z): the track is now map-oriented; left turns have positive curvature.")
    else:
        print("\nSystem not mirrored: the left lap lies left of the right lap.")

    for name, E in (("left", L), ("right", R)):
        plen = np.hypot(*np.diff(E, axis=0).T).sum()
        span = grid[-1] - grid[0]
        flag = "" if plen > 0.9 * span else "  <-- TOO SHORT: position does not follow distance; check the file"
        print(f"Path length {name}: {plen:.0f} m (lap distance {span:.0f} m){flag}")

    C_raw = (L + R) / 2
    gap = np.linalg.norm(C_raw[0] - C_raw[-1])
    mode = "wrap" if gap < 15 else "nearest"
    print(f"\nLength {grid[-1] - grid[0]:.0f} m, start-end distance {gap:.1f} m, boundary mode: {mode}")

    sm = lambda a, sig: gaussian_filter1d(a, sig / STEP, axis=0, mode=mode)
    C = sm(C_raw, SIGMA_CENTRE)
    Ls, Rs = sm(L, SIGMA_EDGE), sm(R, SIGMA_EDGE)
    width = sm(np.linalg.norm(L - R, axis=1), SIGMA_WIDTH)

    T = np.gradient(C, axis=0)
    heading = np.unwrap(np.arctan2(T[:, 1], T[:, 0]))
    curv = sm(np.gradient(heading) / STEP, SIGMA_CENTRE)

    out = pd.DataFrame({
        "s_m": grid - grid[0], "x_m": C[:, 0], "z_m": C[:, 1],
        "w_left_m": width / 2, "w_right_m": width / 2,
        "x_left": Ls[:, 0], "z_left": Ls[:, 1], "x_right": Rs[:, 0], "z_right": Rs[:, 1],
        "heading_rad": heading, "curvature_1pm": curv, "z_flipped": int(flipped)})
    out.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv} ({len(out)} points)")
    print(f"Width: median {np.median(width):.1f} m, min {width.min():.1f} m, max {width.max():.1f} m")
    if width.min() < 8 or width.max() > 25:
        print("  WARNING: width outside 8-25 m; check the laps (selected lap, side, or line offset).")

    fig, ax = plt.subplots(1, 3, figsize=(17, 5.5), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    ax[0].fill(np.r_[Ls[:, 0], Rs[::-1, 0]], np.r_[Ls[:, 1], Rs[::-1, 1]], color="#ddd")
    ax[0].plot(*Ls.T, "k", lw=0.8); ax[0].plot(*Rs.T, "k", lw=0.8)
    ax[0].plot(*C.T, "--", color="gray", lw=0.8)
    ax[0].plot(*C[0], "o", color="red", label="start (s = 0)"); ax[0].legend()
    ax[0].set_aspect("equal"); ax[0].set_title("Track from own laps (x, z)")
    ax[1].plot(out.s_m, width); ax[1].set_title("Track width (m)"); ax[1].set_xlabel("distance (m)")
    ax[2].plot(out.s_m, curv); ax[2].set_title("Curvature (1/m)"); ax[2].set_xlabel("distance (m)")
    fig.tight_layout(); fig.savefig(out_png, dpi=120)
    print(f"Validation figure: {out_png}")


if __name__ == "__main__":
    p = Path("data/processed")
    main(p / "track_left.csv", p / "track_right.csv", p / "track_interlagos.csv", p / "track_check.png")