from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from build_track import clean_lap          

HALF_TRACK = 0.85                       
WINDOW = 80                                
NAMES = {0: "asphalt", 1: "kerb", 7: "grass"}  
COLORS = {1: "#d8232a", 7: "#2e8b3a"}
SIDE_WHEELS = {"left": ["surf_rl", "surf_fl"], "right": ["surf_rr", "surf_fr"]}


def load_track(path):
    T = pd.read_csv(path)
    C = T[["x_m", "z_m"]].to_numpy()
    tang = np.gradient(C, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    n = np.c_[-tang[:, 1], tang[:, 0]]                       
    L = T[["x_left", "z_left"]].to_numpy()
    sign_left = np.sign(np.median(((L - C) * n).sum(axis=1)))  
    flipped = bool(T.z_flipped.iloc[0]) if "z_flipped" in T else False
    return T, C, n, sign_left, flipped


def project(P, s_est, C, n, sign_left):
    """Closest centerline point within +-WINDOW m of the expected distance; returns index and lateral distance."""
    N = len(C)
    offs = np.arange(-WINDOW, WINDOW + 1)
    idx = (np.round(s_est).astype(int)[:, None] + offs[None, :]) % N
    dist = np.linalg.norm(C[idx] - P[:, None, :], axis=2)
    best = idx[np.arange(len(P)), dist.argmin(axis=1)]
    d = ((P - C[best]) * n[best]).sum(axis=1) * sign_left     
    return best, d


def collect(path, name, T, C, n, sign_left, flipped):
    df = pd.read_csv(path)
    missing = [c for c in sum(SIDE_WHEELS.values(), []) if c not in df]
    if missing:
        raise SystemExit(f"{path}: columns {missing} are missing; parse the .bin file again.")
    d0 = df[df.lap_distance >= 0]
    span = d0.groupby("lap_num").lap_distance.agg(lambda s: s.max() - s.min())
    rows = []
    for ln in span[span >= 0.9 * span.max()].index:
        lap = clean_lap(d0[d0.lap_num == ln], f"{name} lap {ln}")
        P = lap[["x", "z"]].to_numpy(float)
        if flipped:
            P = P * [1, -1]                                  
        i, dc = project(P, lap.lap_distance.to_numpy(float), C, n, sign_left)
        for side, cols in SIDE_WHEELS.items():
            dw = dc + (HALF_TRACK if side == "left" else -HALF_TRACK)
            for col in cols:
                rows.append(pd.DataFrame({"i": i, "side": side, "wheel": col[5:], "d_m": dw,
                                          "code": lap[col].to_numpy(int), "file": name, "lap": ln}))
    return pd.concat(rows, ignore_index=True)


def sections(sub, step=2, gap=6, min_len=4):
    """Contiguous sections of measured surface by distance."""
    s = np.sort(np.unique((sub.s_m // step * step).to_numpy()))
    out, start, prev = [], None, None
    for v in s:
        if start is None:
            start = prev = v
        elif v - prev <= gap:
            prev = v
        else:
            out.append((start, prev + step)); start = prev = v
    if start is not None:
        out.append((start, prev + step))
    return [(a, b) for a, b in out if b - a >= min_len]


def main(proc=Path("data/processed")):
    T, C, n, sign_left, flipped = load_track(proc / "track_interlagos.csv")
    print(f"Mirroring from build_track: {flipped}; left lap lies on the {'+' if sign_left > 0 else '-'} side of the centerline (expected +)")
    half = T.w_left_m.to_numpy()                             
    pts = pd.concat([collect(proc / f"track_{k}.csv", k, T, C, n, sign_left, flipped) for k in ("left", "right")],
                    ignore_index=True)
    pts["s_m"] = T.s_m.to_numpy()[pts.i]
    pts["edge_offset_m"] = np.abs(pts.d_m) - half[pts.i]  
    pts = pts[np.abs(pts.d_m) < 30].copy()
    wp = C[pts.i] + (pts.d_m.to_numpy() * sign_left)[:, None] * n[pts.i]
    pts["x"], pts["z"] = wp[:, 0], wp[:, 1]
    pts.drop(columns=["i"]).to_csv(proc / "track_surface.csv", index=False)

    print("\nSurface per wheel measurement:")
    tab = pts.groupby("code").agg(count=("code", "size"),
                                  median_past_edge_m=("edge_offset_m", "median")).round(2)
    tab.insert(0, "name", [NAMES.get(c, "see specification") for c in tab.index])
    print(tab.to_string())

    for code in (1, 7):
        sub = pts[(pts.code == code)]
        print(f"\n{NAMES[code].capitalize()}: measured sections (distance in m, track side, position relative to edge)")
        for side, flag in (("left", sub.d_m > 0), ("right", sub.d_m < 0)):
            part = sub[flag]
            for a, b in sections(part):
                seg = part[(part.s_m >= a) & (part.s_m < b)]
                print(f"  {a:5.0f}-{b:5.0f} m  {side:6s}  median {seg.edge_offset_m.median():+.1f} m from edge (plus = outside)")

    fig, ax = plt.subplots(1, 2, figsize=(17, 7), gridspec_kw={"width_ratios": [1, 1.5]})
    ax[0].plot(T.x_left, T.z_left, "k", lw=0.7); ax[0].plot(T.x_right, T.z_right, "k", lw=0.7)
    for code, col in COLORS.items():
        s_ = pts[pts.code == code]
        ax[0].scatter(s_.x, s_.z, s=4, c=col, label=NAMES[code])
    other = pts[~pts.code.isin([0, 1, 7])]
    if len(other):
        ax[0].scatter(other.x, other.z, s=4, c="orange", label="other codes")
    ax[0].set_aspect("equal"); ax[0].legend(markerscale=3); ax[0].set_title("Kerbs and grass on track (x, z)")
    base = pts[pts.code == 0].sample(min(8000, (pts.code == 0).sum()), random_state=0)
    ax[1].scatter(base.s_m, base.edge_offset_m, s=2, c="#cccccc", label="asphalt")
    for code, col in COLORS.items():
        s_ = pts[pts.code == code]
        ax[1].scatter(s_.s_m, s_.edge_offset_m, s=4, c=col, label=NAMES[code])
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xlabel("distance (m)"); ax[1].set_ylabel("relative to track edge (m, plus = outside)")
    ax[1].set_title("Where are the wheels relative to the edge?"); ax[1].legend(markerscale=3)
    fig.tight_layout(); fig.savefig(proc / "track_surface.png", dpi=120)
    print(f"\nSaved: {proc / 'track_surface.csv'} and {proc / 'track_surface.png'}")


if __name__ == "__main__":
    main()