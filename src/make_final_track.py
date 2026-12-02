from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.spatial import cKDTree

PROC = Path("data/processed")
MIN_SAMPLES = 3        
NEAR_EDGE_M = 0.5      
SIGMA_M = 5.0          
CHECK_M = 2.0        


def fine(P, step=0.1):
    """Linearly interpolate points (circularly) so distance is not determined by point spacing."""
    N = len(P)
    u = np.arange(0, N, step)
    i = u.astype(int) % N
    f = (u - np.floor(u))[:, None]
    return P[i] * (1 - f) + P[(i + 1) % N] * f


def surface_flags(own, w_left, w_right):
    """Per point and side: whether surface was measured beside the edge and whether it is kerb or grass.
    known: wheel measurements existed at or beyond the edge (otherwise the surface is unknown, NOT asphalt)."""
    path = PROC / "track_surface.csv"
    if not path.exists():
        print("track_surface.csv not found: surface data will not be added (run surface_map.py first).")
        return {}
    sf = pd.read_csv(path, usecols=["s_m", "d_m", "code"])
    N = len(own)
    i = np.rint(sf.s_m.to_numpy() - own.s_m.iloc[0]).astype(int)
    keep = (i >= 0) & (i < N)
    sf, i = sf[keep], i[keep]
    out = {}
    for side, sign, w in (("left", 1, w_left), ("right", -1, w_right)):
        near = sign * sf.d_m.to_numpy() >= w[i] - NEAR_EDGE_M
        count = lambda mask: uniform_filter1d(np.bincount(i[mask], minlength=N).astype(float), 5, mode="wrap") * 5
        known = count(near)
        out[f"surf_known_{side}"] = (known >= MIN_SAMPLES).astype(int)
        out[f"kerb_{side}"] = (count(near & (sf.code.to_numpy() == 1)) >= MIN_SAMPLES).astype(int)
        out[f"grass_{side}"] = (count(near & (sf.code.to_numpy() == 7)) >= MIN_SAMPLES).astype(int)
    return out


def main():
    own = pd.read_csv(PROC / "track_interlagos.csv")
    tum = pd.read_csv(PROC / "tumftm_aligned.csv")

    C = own[["x_m", "z_m"]].to_numpy()
    tang = np.gradient(C, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    n_left = np.c_[-tang[:, 1], tang[:, 0]]                    

    Tc, Ra, La = (fine(tum[c].to_numpy()) for c in (["x", "y"], ["x_right", "y_right"], ["x_left", "y_left"]))
    dist, j = cKDTree(Tc).query(C)

    lat_a = ((Ra[j] - C) * n_left).sum(axis=1)
    lat_b = ((La[j] - C) * n_left).sum(axis=1)
    left_lat = np.maximum(lat_a, lat_b)                        
    right_lat = np.minimum(lat_a, lat_b)

    sm = lambda a: gaussian_filter1d(a, SIGMA_M, mode="wrap")
    w_left, w_right = sm(left_lat), sm(-right_lat)

    own_w = (own.w_left_m + own.w_right_m).to_numpy()
    width = w_left + w_right
    diff = own_w - width
    check = (np.abs(diff) > CHECK_M).astype(int)

    out = pd.DataFrame({
        "s_m": own.s_m, "x_m": C[:, 0], "y_m": C[:, 1],
        "heading_rad": own.heading_rad, "curvature_1pm": own.curvature_1pm,
        "w_left_m": w_left, "w_right_m": w_right,
        "width_own_m": own_w, "width_diff_m": diff, "check": check,
        "x_left": C[:, 0] + n_left[:, 0] * w_left, "y_left": C[:, 1] + n_left[:, 1] * w_left,
        "x_right": C[:, 0] - n_left[:, 0] * w_right, "y_right": C[:, 1] - n_left[:, 1] * w_right})
    flags = surface_flags(own, w_left, w_right)
    for k, v in flags.items():
        out[k] = v
    out.to_csv(PROC / "track_final.csv", index=False)

    print(f"Points: {len(out)}, length {out.s_m.iloc[-1]:.0f} m")
    print(f"Distance from my centerline to the TUMFTM centerline: average {dist.mean():.1f} m, max {dist.max():.1f} m")
    print(f"Final width: median {np.median(width):.1f} m, min {width.min():.1f} m, max {width.max():.1f} m")
    print(f"  left of centerline median {np.median(w_left):.1f} m, right {np.median(w_right):.1f} m")
    print(f"Own width differs by >{CHECK_M:.0f} m at {int(check.sum())} of {len(out)} points ({100 * check.mean():.0f}%)")
    if flags:
        for side in ("left", "right"):
            print(f"Surface {side}: known on {100 * flags[f'surf_known_{side}'].mean():.0f}% of the track, "
                  f"kerb on {int(flags[f'kerb_{side}'].sum())} m, grass on {int(flags[f'grass_{side}'].sum())} m")
    if width.min() < 7 or width.max() > 22:
        print("  WARNING: width outside 7-22 m; check the alignment with TUMFTM.")

    fig, ax = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1, 1.2]})
    ax[0].fill(np.r_[out.x_left, out.x_right[::-1]], np.r_[out.y_left, out.y_right[::-1]], color="#ddd")
    ax[0].plot(out.x_left, out.y_left, "k", lw=0.8); ax[0].plot(out.x_right, out.y_right, "k", lw=0.8)
    bad = out[out.check == 1]
    ax[0].scatter(bad.x_m, bad.y_m, s=5, c="#d8232a", label=f"own width differs by >{CHECK_M:.0f} m")
    for side, sx, sy in (("left", "x_left", "y_left"), ("right", "x_right", "y_right")):
        if f"kerb_{side}" in out:
            k, g = out[out[f"kerb_{side}"] == 1], out[(out[f"grass_{side}"] == 1) & (out[f"kerb_{side}"] == 0)]
            ax[0].scatter(g[sx], g[sy], s=5, c="#2e8b3a", label="grass" if side == "left" else None)
            ax[0].scatter(k[sx], k[sy], s=5, c="#d8232a", marker="s", label="kerb" if side == "left" else None)
    ax[0].plot(*C[0], "o", color="#2e8b3a", label="start")
    ax[0].set_aspect("equal"); ax[0].legend(); ax[0].set_title("Final track")
    ax[1].plot(out.s_m, width, label="final (TUMFTM edges)")
    ax[1].plot(out.s_m, own_w, alpha=0.6, label="my own width")
    ax[1].set_xlabel("distance (m)"); ax[1].set_ylabel("width (m)"); ax[1].legend()
    ax[1].set_title("Track width")
    fig.tight_layout(); fig.savefig(PROC / "track_final.png", dpi=120)
    print(f"Saved: {PROC / 'track_final.csv'} and {PROC / 'track_final.png'}")


if __name__ == "__main__":
    main()