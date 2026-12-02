import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

PROC, EXT = Path("data/processed"), Path("data/external")
URL = "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks/SaoPaulo.csv"


def load_tumftm():
    f = EXT / "SaoPaulo.csv"
    if not f.exists():
        EXT.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, f)
    return pd.read_csv(f, comment="#", header=None, names=["x", "y", "w_right", "w_left"])


def resample_closed(P, n=800):
    P = np.vstack([P, P[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    u = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])]


def length_closed(P):
    return np.hypot(*np.diff(np.vstack([P, P[:1]]), axis=0).T).sum()


def signed_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)       


def edges(C, w_r, w_l):
    d = np.gradient(C, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    right = np.c_[d[:, 1], -d[:, 0]]
    return C + right * w_r[:, None], C - right * w_l[:, None]


def main():
    own = pd.read_csv(PROC / "track_interlagos.csv")
    O = own[["x_m", "z_m"]].to_numpy()
    own_w = (own.w_left_m + own.w_right_m).to_numpy()

    t = load_tumftm()
    Tc = t[["x", "y"]].to_numpy()
    Re, Le = edges(Tc, t.w_right.to_numpy(), t.w_left.to_numpy())

    Or, Tr = resample_closed(O), resample_closed(Tc)
    tree = cKDTree(Or)
    cP, cF = Tr.mean(axis=0), Or.mean(axis=0)

    def apply(P, theta, flip, c):
        f = np.array([1, -1 if flip else 1])
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        return ((P - cP) * f) @ R.T + c

    best = (np.inf, 0.0, False)
    for flip in (False, True):
        for deg in np.arange(0, 360, 1.0):
            cost = tree.query(apply(Tr, np.radians(deg), flip, cF))[0].mean()
            if cost < best[0]:
                best = (cost, deg, flip)
    _, deg0, flip = best
    for deg in np.arange(deg0 - 1, deg0 + 1, 0.05):
        cost = tree.query(apply(Tr, np.radians(deg), flip, cF))[0].mean()
        if cost < best[0]:
            best = (cost, deg, flip)
    _, deg, flip = best
    theta = np.radians(deg)
    for _ in range(10):
        Q = apply(Tr, theta, flip, cF)
        cF = cF + (Or[tree.query(Q)[1]] - Q).mean(axis=0)

    Ta, Ra, La = (apply(P, theta, flip, cF) for P in (Tc, Re, Le))

    N = len(Ta)
    u = np.arange(0, N, 0.1)
    fine_idx = u.astype(int) % N
    nxt = (fine_idx + 1) % N
    frac = (u - np.floor(u))[:, None]
    Tf = Ta[fine_idx] * (1 - frac) + Ta[nxt] * frac
    wf = ((t.w_right + t.w_left).to_numpy()[fine_idx] * (1 - frac[:, 0])
          + (t.w_right + t.w_left).to_numpy()[nxt] * frac[:, 0])
    dist, j = cKDTree(Tf).query(O)
    tum_w = wf[j]
    diff_w = own_w - tum_w

    print(f"Alignment: rotation {deg:.1f} degrees, TUMFTM mirrored relative to my track: {flip}")
    print(f"  (expected: False, my track is already corrected for the game's mirroring)")
    same_dir = np.sign(signed_area(O)) == np.sign(signed_area(Ta))
    print(f"Driving direction in the data: my track {'counterclockwise' if signed_area(O) > 0 else 'clockwise'}, "
          f"TUMFTM {'counterclockwise' if signed_area(Ta) > 0 else 'clockwise'} "
          f"({'same' if same_dir else 'reversed, no issue for this comparison'})")
    print(f"Centerline length: my track {length_closed(O):.0f} m, TUMFTM {length_closed(Tc):.0f} m")
    print(f"\nDistance between centerlines: average {dist.mean():.1f} m, 95th percentile {np.percentile(dist, 95):.1f} m, max {dist.max():.1f} m")
    print(f"Width: my track median {np.median(own_w):.1f} m, TUMFTM median {np.median(tum_w):.1f} m, "
          f"median difference {np.median(diff_w):+.1f} m (plus = my track is wider)")
    print(f"  difference spread (5%-95%): {np.percentile(diff_w, 5):+.1f} to {np.percentile(diff_w, 95):+.1f} m")
    if dist.mean() > 10:
        print("  WARNING: the centerlines are on average more than 10 m apart; the alignment or one of the tracks is incorrect.")

    pd.DataFrame({"x": Ta[:, 0], "y": Ta[:, 1], "w_right": t.w_right, "w_left": t.w_left,
                  "x_right": Ra[:, 0], "y_right": Ra[:, 1], "x_left": La[:, 0], "y_left": La[:, 1]}) \
        .to_csv(PROC / "tumftm_aligned.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(18, 6.5), gridspec_kw={"width_ratios": [1.2, 1.3, 1.3]})
    ax[0].plot(own.x_left, own.z_left, "k", lw=0.8, label="my edges")
    ax[0].plot(own.x_right, own.z_right, "k", lw=0.8)
    ax[0].plot(*Ra.T, color="#d8232a", lw=0.8, ls="--", label="TUMFTM edges")
    ax[0].plot(*La.T, color="#d8232a", lw=0.8, ls="--")
    ax[0].plot(*O[0], "o", color="#2e8b3a", label="start (my track)")
    ax[0].set_aspect("equal"); ax[0].legend(); ax[0].set_title("My track and TUMFTM after alignment")
    ax[1].plot(own.s_m, dist); ax[1].set_xlabel("distance (m)"); ax[1].set_ylabel("m")
    ax[1].set_title("Distance between centerlines")
    ax[2].plot(own.s_m, own_w, label="my track"); ax[2].plot(own.s_m, tum_w, label="TUMFTM")
    ax[2].set_xlabel("distance (m)"); ax[2].set_ylabel("width (m)"); ax[2].legend()
    ax[2].set_title("Track width")
    fig.tight_layout(); fig.savefig(PROC / "compare_tumftm.png", dpi=120)
    print(f"\nSaved: {PROC / 'tumftm_aligned.csv'} and {PROC / 'compare_tumftm.png'}")


if __name__ == "__main__":
    main()