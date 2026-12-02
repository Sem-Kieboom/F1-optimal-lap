import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from animate_lap import _draw_track, _CAR_PARTS, GRASS    

REAL, BASE = "#27F4D2", "#1f77b4"


def resample_closed(P, n=800):
    P = np.vstack([P, P[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    u = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])]


def align_to_track(P, C):
    """Rotate, mirror, and translate the FastF1 path P (meters) onto the track centerline C."""
    Cr = resample_closed(C)
    tree = cKDTree(Cr)
    sub = P[np.linspace(0, len(P) - 1, 400).astype(int)]
    cP, cC = sub.mean(axis=0), Cr.mean(axis=0)

    def apply(Q, theta, flip, c):
        f = np.array([1, -1 if flip else 1])
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        return ((Q - cP) * f) @ R.T + c

    best = (np.inf, 0.0, False)
    for flip in (False, True):
        for deg in np.arange(0, 360, 1.0):
            cost = tree.query(apply(sub, np.radians(deg), flip, cC))[0].mean()
            if cost < best[0]:
                best = (cost, deg, flip)
    _, d0, flip = best
    for deg in np.arange(d0 - 1, d0 + 1, 0.05):
        cost = tree.query(apply(sub, np.radians(deg), flip, cC))[0].mean()
        if cost < best[0]:
            best = (cost, deg, flip)
    _, deg, flip = best
    theta = np.radians(deg)
    for _ in range(10):
        Q = apply(sub, theta, flip, cC)
        cC = cC + (Cr[tree.query(Q)[1]] - Q).mean(axis=0)
    Qall = apply(P, theta, flip, cC)
    resid = tree.query(Qall)[0]
    print(f"Aligning FastF1 -> track: rotation {deg:.1f} degrees, mirrored: {flip}, "
          f"mean distance to centerline {resid.mean():.1f} m, max {resid.max():.1f} m")
    return Qall


def project_s(Q, C, s_m, L):
    """Distance along the track for each point of the aligned path (monotonic, starting at the start line)."""
    idx = cKDTree(C).query(Q)[1]
    s = s_m[idx].astype(float)
    for k in range(1, len(s)):                                   
        while s[k] - s[k - 1] < -L / 2:
            s[k:] += L
    if s[0] > L / 2:
        s -= L
    return np.maximum.accumulate(s)


def _parts(real):
    out = []
    for color, pts in _CAR_PARTS:
        if color == "#d8232a":
            color = REAL if real else BASE
        if color == "#ffd23f" and not real:
            color = "#9ecae1"
        out.append((color, np.array(pts) * 2.0))
    return out


def animate_compare(real, base, track, edges, out="compare.mp4", fps=25, speedup=1.0, window=120, window_max= 350,
                    t_start=0.0, t_end=None, smooth_s=0.4, cam_smooth_s=1.2):
    """
    real, base: dict with t, s, x, y, v (km/h), thr (0-100), brk (0-100)  [s = distance along the track]
    track: dict with L (track length) and x0, y0 (start point); edges: (right edge, left edge)
    """
    T_real, T_base = real["t"][-1], base["t"][-1]
    T = max(T_real, T_base)
    t_end = T if t_end is None else min(t_end, T)
    tn = np.arange(t_start, t_end, speedup / fps)
    k = fps / speedup

    def at(d, key):
        return PchipInterpolator(d["t"], d[key])(np.clip(tn, d["t"][0], d["t"][-1]))

    rx, ry = (gaussian_filter1d(at(real, c), smooth_s * k, mode="nearest") for c in ("x", "y"))
    bx, by = (gaussian_filter1d(at(base, c), smooth_s * 0.25 * k, mode="nearest") for c in ("x", "y"))
    cx, cy = (gaussian_filter1d(a, cam_smooth_s * k, mode="nearest")
              for a in ((rx + bx) / 2, (ry + by) / 2))
    dist = np.hypot(rx - bx, ry - by)
    zoom = gaussian_filter1d(np.clip(dist * 0.6 + 40, window, window_max), cam_smooth_s * 1.5 * k, mode="nearest")
    head = lambda x, y, sm: gaussian_filter1d(np.unwrap(np.arctan2(np.gradient(y), np.gradient(x))),
                                              sm * k, mode="nearest")
    rh, bh = head(rx, ry, 0.3), head(bx, by, 0.3)
    rv, bv = np.interp(tn, real["t"], real["v"]), np.interp(tn, base["t"], base["v"])
    rthr, rbrk = np.interp(tn, real["t"], real["thr"]), np.interp(tn, real["t"], real["brk"])
    bthr, bbrk = np.interp(tn, base["t"], base["thr"]), np.interp(tn, base["t"], base["brk"])

    tcap = np.minimum(tn, T_real)
    s_real_now = np.interp(tcap, real["t"], real["s"])
    gap = tcap - np.interp(s_real_now, base["s"], base["t"])

    fig_w, fig_h = 10, 8
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#111")
    ax = fig.add_axes([0.02, 0.38, 0.96, 0.60], facecolor=GRASS)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    w_ref = np.sqrt(window * window_max)
    pt_per_m = min(fig_w * 0.96 * 72 / (2 * w_ref), fig_h * 0.60 * 72 / (1.6 * w_ref))
    _draw_track(ax, *edges, track["x0"], track["y0"], pt_per_m, None)

    bpatch = [Polygon(p, closed=True, fc=c, ec="none", alpha=0.8, zorder=9) for c, p in _parts(False)]
    rpatch = [Polygon(p, closed=True, fc=c, ec="none", zorder=10) for c, p in _parts(True)]
    for p in bpatch + rpatch:
        ax.add_patch(p)
    bbase, rbase = [p.get_xy().copy() for p in bpatch], [p.get_xy().copy() for p in rpatch]

    # Speed graph with cursor
    sp = fig.add_axes([0.07, 0.19, 0.60, 0.15], facecolor="#1c1c1c")
    sp.plot(real["s"], real["v"], color=REAL, lw=1.2); sp.plot(base["s"], base["v"], color=BASE, lw=1.2)
    sp.set_xlim(0, track["L"]); sp.set_ylim(0, max(real["v"].max(), base["v"].max()) * 1.05)
    sp.tick_params(colors="#aaa", labelsize=8); sp.set_ylabel("km/h", color="#aaa", fontsize=8)
    for s_ in sp.spines.values():
        s_.set_color("#444")
    cursor = sp.axvline(0, color="white", lw=1)

    def bars(y, label, color):
        out = []
        for x0, name in ((0.07, "THROTTLE"), (0.39, "BRAKE")):
            b = fig.add_axes([x0, y, 0.28, 0.022], facecolor="#222")
            b.set_xlim(0, 100); b.set_ylim(0, 1); b.set_xticks([]); b.set_yticks([])
            for s_ in b.spines.values():
                s_.set_visible(False)
            bar = b.barh([0.5], [0], height=0.9, color="#2ecc71" if name == "THROTTLE" else "#e74c3c")[0]
            b.text(2, 0.5, f"{label} {name}", color="white", va="center", fontsize=8, fontweight="bold")
            out.append(bar)
        return out
    rgas, rbrake = bars(0.11, "REAL", REAL)
    bgas, bbrake = bars(0.07, "BASELINE", BASE)

    t_real_txt = fig.text(0.70, 0.31, "", color=REAL, fontsize=15, fontweight="bold")
    t_base_txt = fig.text(0.70, 0.265, "", color=BASE, fontsize=15, fontweight="bold")
    t_gap_txt = fig.text(0.70, 0.21, "", color="white", fontsize=12)
    t_clock = fig.text(0.70, 0.17, "", color="#aaa", fontsize=10)
    fig.text(0.07, 0.025, f"real lap {T_real:.1f} s   baseline {T_base:.1f} s", color="#aaa", fontsize=9)

    def place(patches, base_shapes, x, y, h, f=1.0):
        c, s = np.cos(h), np.sin(h)
        R = np.array([[c, -s], [s, c]])
        for p, b in zip(patches, base_shapes):
            p.set_xy(b * f @ R.T + [x, y])

    def update(i):
        w = zoom[i]
        ax.set_xlim(cx[i] - w, cx[i] + w)
        ax.set_ylim(cy[i] - w * 0.8, cy[i] + w * 0.8)
        f = (w / window) ** 0.7
        place(bpatch, bbase, bx[i], by[i], bh[i], f)
        place(rpatch, rbase, rx[i], ry[i], rh[i], f)
        cursor.set_xdata([s_real_now[i], s_real_now[i]])
        rgas.set_width(rthr[i]); rbrake.set_width(rbrk[i]); bgas.set_width(bthr[i]); bbrake.set_width(bbrk[i])
        t_real_txt.set_text(f"real      {rv[i]:3.0f} km/h")
        t_base_txt.set_text(f"baseline  {bv[i]:3.0f} km/h")
        t_gap_txt.set_text(f"baseline {abs(gap[i]):.1f} s {'in front of' if gap[i] >= 0 else 'behind'}")
        t_clock.set_text(f"{tn[i]:5.1f} s")

    anim = FuncAnimation(fig, update, frames=len(tn), interval=1000 / fps, blit=False)
    if out is not None:
        if str(out).endswith(".gif"):
            anim.save(out, writer=PillowWriter(fps=fps))
        else:
            try:
                import imageio_ffmpeg
                matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError:
                pass
            anim.save(out, writer=FFMpegWriter(fps=fps, bitrate=3500))
        plt.close(fig)
        print(f"Saved: {out} ({len(tn)} frames)")
    return anim


def prepare(tel, T, B):
    """tel: FastF1 telemetry (X, Y in 1/10 m, Speed, Throttle, Brake, Time). T: track table, B: baseline."""
    C = T[["x_m", "y_m"]].to_numpy()
    ds = np.hypot(*(np.roll(C, -1, axis=0) - C).T)
    L = ds.sum()

    tel = tel.drop_duplicates("Time")
    t = tel["Time"].dt.total_seconds().to_numpy()
    P = np.c_[tel["X"].to_numpy(), tel["Y"].to_numpy()] / 10.0
    Q = align_to_track(P, C)
    s = project_s(Q, C, T.s_m.to_numpy(), L)
    ok = np.r_[True, np.diff(t) > 0]
    real = dict(t=t[ok] - t[ok][0], s=s[ok], x=Q[ok, 0], y=Q[ok, 1], v=tel["Speed"].to_numpy(float)[ok],
                thr=np.clip(tel["Throttle"].to_numpy(float)[ok], 0, 100),
                brk=tel["Brake"].to_numpy(float)[ok] * 100)

    lap_time = float(B.lap_time_s.iloc[0])
    base = dict(
        t=np.r_[B.t_s.to_numpy(), lap_time], s=np.r_[B.s_m.to_numpy(), L],
        x=np.r_[B.x_m.to_numpy(), B.x_m.iloc[0]], y=np.r_[B.y_m.to_numpy(), B.y_m.iloc[0]],
        v=np.r_[B.v_kmh.to_numpy(), B.v_kmh.iloc[0]], thr=np.r_[B.throttle_pct.to_numpy(), B.throttle_pct.iloc[0]],
        brk=np.r_[B.brake_pct.to_numpy(), B.brake_pct.iloc[0]])
    return real, base, dict(L=L, x0=C[0, 0], y0=C[0, 1])


def load_fastf1_lap(year, session_name, driver=None):
    import fastf1
    cache = Path("cache"); cache.mkdir(exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(cache))
    try:
        session = fastf1.get_session(year, "Brazil", session_name)
    except Exception:
        session = fastf1.get_session(year, "São Paulo", session_name)
    session.load(laps=True, telemetry=True, weather=False, messages=False)
    laps = session.laps
    ok = (laps["Compound"].isin(["SOFT", "MEDIUM", "HARD"]) & laps["LapTime"].notna()
          & laps["PitInTime"].isna() & laps["PitOutTime"].isna() & (laps["TrackStatus"] == "1"))
    if driver:
        ok = ok & (laps["Driver"] == driver.upper())
    cand = laps[ok]
    if cand.empty:
        raise SystemExit("No suitable lap found (dry tyres, no pit stop, green flag).")
    lap = cand.loc[cand["LapTime"].idxmin()]
    print(f"Selected lap: {lap['Driver']}, lap {int(lap['LapNumber'])}, {lap['Compound']}, "
          f"{lap['LapTime']} ({year} {session_name})")
    if year == 2026 and session_name == "Q":
        print("  NOTE: the 2026 qualifying session was wet; use --session R or --year 2025 for a dry lap.")
    return lap.get_telemetry()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--session", default="R", help="R, Q, FP1, FP2, FP3")
    ap.add_argument("--driver", default=None, help="three-letter code, e.g. ANT")
    ap.add_argument("--track", default="data/processed/track_final.csv")
    ap.add_argument("--baseline", default="data/processed/baseline_profile.csv")
    ap.add_argument("--out", default="data/processed/compare.mp4")
    ap.add_argument("--t-start", type=float, default=0.0)
    ap.add_argument("--t-end", type=float, default=None)
    ap.add_argument("--speedup", type=float, default=1.0)
    ap.add_argument("--window", type=float, default=120)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--window-max", type=float, default=350)
    a = ap.parse_args()

    T, B = pd.read_csv(a.track), pd.read_csv(a.baseline)
    tel = load_fastf1_lap(a.year, a.session, a.driver)
    real, base, track = prepare(tel, T, B)
    print(f"Real lap {real['t'][-1]:.2f} s, baseline {base['t'][-1]:.2f} s "
          f"(difference {real['t'][-1] - base['t'][-1]:+.2f} s)")
    edges = (T[["x_right", "y_right"]].to_numpy(), T[["x_left", "y_left"]].to_numpy())
    animate_compare(real, base, track, edges, out=a.out, fps=a.fps, speedup=a.speedup,
                    window=a.window, window_max=a.window_max, t_start=a.t_start, t_end=a.t_end)


if __name__ == "__main__":
    main()