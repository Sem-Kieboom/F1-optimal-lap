"""Animeer een ronde in 2D: camera volgt de auto, HUD met snelheid, gas en rem.

Werkt met FastF1-data (rem is aan/uit) en later met gamedata (rem 0-100%).
Verwacht arrays in meters, km/h en procenten (0-100).
style="realistic": gras, asfalt, rood-witte kerbs in de bochten, finishlijn en een F1-auto.
style="simple": donkere kaart met een driehoekje.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

GRASS, ASPHALT = "#2e6b34", "#3d3d42"

# F1-auto van boven, in meters, neus naar +x. (lengte ~5,5 m, breedte ~2 m)
_CAR_PARTS = [
    ("#d8232a", [(-2.2, -0.45), (0.4, -0.35), (2.0, -0.12), (2.0, 0.12), (0.4, 0.35), (-2.2, 0.45)]),   # carrosserie
    ("#222",    [(1.9, -1.0), (2.8, -1.0), (2.8, 1.0), (1.9, 1.0)]),                                    # voorvleugel
    ("#222",    [(-2.9, -0.85), (-2.2, -0.85), (-2.2, 0.85), (-2.9, 0.85)]),                            # achtervleugel
    ("#111",    [(1.1, -1.05), (1.8, -1.05), (1.8, -0.7), (1.1, -0.7)]),                                # wielen
    ("#111",    [(1.1, 0.7), (1.8, 0.7), (1.8, 1.05), (1.1, 1.05)]),
    ("#111",    [(-1.8, -1.1), (-0.9, -1.1), (-0.9, -0.7), (-1.8, -0.7)]),
    ("#111",    [(-1.8, 0.7), (-0.9, 0.7), (-0.9, 1.1), (-1.8, 1.1)]),
    ("#ffd23f", [(-0.3, -0.2), (0.3, -0.2), (0.3, 0.2), (-0.3, 0.2)]),                                  # cockpit
]


def _resample(t, arrays, fps, speedup):
    t = np.asarray(t, float) - np.asarray(t, float)[0]
    tn = np.arange(0, t[-1], speedup / fps)
    return tn, [PchipInterpolator(t, np.asarray(a, float))(tn) for a in arrays]


def _runs(mask):
    """Begin- en eindindex van aaneengesloten True-stukken."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _draw_track(ax, R, L, x0, y0, pt_per_m, corners):
    R, L = (np.vstack([e, e[:1]]) for e in (R, L))           # sluit de lus
    M = (R + L) / 2
    ax.fill(np.r_[R[:, 0], L[::-1, 0]], np.r_[R[:, 1], L[::-1, 1]], color=ASPHALT, zorder=1)
    for E in (R, L):
        ax.plot(*E.T, color="white", lw=0.8 * pt_per_m * 0.5, zorder=2, solid_capstyle="butt")

    # kerbs alleen waar de bocht scherp is (kromming van de middenlijn)
    ds = np.hypot(*np.diff(M, axis=0).T)
    th = np.unwrap(np.arctan2(np.gradient(M[:, 1]), np.gradient(M[:, 0])))
    curv = np.abs(gaussian_filter1d(np.gradient(th) / np.r_[ds, ds[-1]], 3))
    curved = curv > 1 / 250
    kerb_w = 1.6 * pt_per_m
    seg = 3.0 * pt_per_m                                       # lengte van één rood/wit blokje
    for a, b in _runs(curved):
        if b - a < 4:
            continue
        for E in (R, L):
            ax.plot(*E[a:b].T, color="#d8232a", lw=kerb_w, zorder=3, solid_capstyle="butt")
            ax.plot(*E[a:b].T, color="white", lw=kerb_w, zorder=3, solid_capstyle="butt",
                    linestyle=(0, (seg / kerb_w, seg / kerb_w)))

    # start/finish: dichtstbijzijnde punt van de baan bij de beginpositie van de ronde
    i = np.argmin(np.hypot(M[:, 0] - x0, M[:, 1] - y0))
    ax.plot([R[i, 0], L[i, 0]], [R[i, 1], L[i, 1]], color="white", lw=2.2 * pt_per_m, zorder=4,
            solid_capstyle="butt")
    ax.plot([R[i, 0], L[i, 0]], [R[i, 1], L[i, 1]], color="black", lw=2.2 * pt_per_m, zorder=4,
            solid_capstyle="butt", linestyle=(0, (1.1 * pt_per_m / (2.2 * pt_per_m),) * 2))

    if corners is not None:
        for (cx_, cy_), n in zip(*corners):
            ax.text(cx_, cy_, str(n), color="white", fontsize=9, ha="center", va="center", zorder=5,
                    bbox=dict(boxstyle="circle,pad=0.25", fc="#111", ec="white", lw=0.8, alpha=0.85))


def animate_lap(t, x, y, speed, throttle, brake, edges=None, out="lap.mp4",
                window=150, fps=30, speedup=1.0, t_start=0, t_end=None, trail_s=3.0,
                smooth_s=0.4, cam_smooth_s=1.2, style="realistic", corners=None, car_scale=2.0):
    """
    t         tijd in seconden sinds start ronde
    x, y      positie in meters;  speed km/h;  throttle, brake: 0-100
    edges     (rechterrand, linkerrand), elk (N, 2) in dezelfde meters (nodig voor style="realistic")
    window    halve breedte van het beeld in meters (kleiner = meer ingezoomd)
    style     "realistic" of "simple"
    corners   optioneel ((N,2) posities, lijst bochtnummers)
    car_scale vergroting van de auto (1 = ware grootte, 2 is beter leesbaar)
    smooth_s / cam_smooth_s  gladstrijken van positie / camera in seconden
    speedup   2.0 = twee keer zo snel als realtime;  t_start/t_end  alleen een stuk renderen
    """
    t = np.asarray(t, float)
    m = (t >= t_start) & (t <= (t_end if t_end is not None else t[-1]))
    tn, (xn, yn, vn, thn, brn) = _resample(
        t[m], [np.asarray(a)[m] for a in (x, y, speed, throttle, brake)], fps, speedup)
    k = fps / speedup
    xn, yn = (gaussian_filter1d(a, smooth_s * k, mode="nearest") for a in (xn, yn))
    vn = gaussian_filter1d(vn, 0.15 * k, mode="nearest")
    cx, cy = (gaussian_filter1d(a, cam_smooth_s * k, mode="nearest") for a in (xn, yn))
    heading = gaussian_filter1d(np.unwrap(np.arctan2(np.gradient(yn), np.gradient(xn))),
                                0.3 * k, mode="nearest")
    trail_n = max(2, int(trail_s * k))

    real = style == "realistic" and edges is not None
    fig_w, fig_h = 9, 7
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#111")
    ax = fig.add_axes([0.02, 0.22, 0.96, 0.76], facecolor=GRASS if real else "#1c1c1c")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    pt_per_m = min(fig_w * 0.96 * 72 / (2 * window), fig_h * 0.76 * 72 / (1.6 * window))

    if real:
        _draw_track(ax, *edges, x[0], y[0], pt_per_m, corners)
        trail, = ax.plot([], [], color="white", lw=0.5 * pt_per_m, alpha=0.18, zorder=6)  # bandensporen
        patches = [Polygon(np.array(p), closed=True, fc=c, ec="none", zorder=10) for c, p in _CAR_PARTS]
        for p in patches: ax.add_patch(p)
        base = [np.array(p) * car_scale for _, p in _CAR_PARTS]
        car = None
    else:
        if edges is not None:
            R, L = (np.vstack([e, e[:1]]) for e in edges)
            ax.fill(np.r_[R[:, 0], L[::-1, 0]], np.r_[R[:, 1], L[::-1, 1]], color="#3a3a3a", zorder=0)
            ax.plot(*R.T, color="#bbb", lw=1.2); ax.plot(*L.T, color="#bbb", lw=1.2)
        ax.plot(x, y, color="#666", lw=1, ls="--", zorder=1)
        trail, = ax.plot([], [], color="#00d1ff", lw=3, zorder=2)
        car, = ax.plot([], [], marker=(3, 0, 0), ms=14, color="#ffcc00", mec="k", ls="", zorder=3)

    hud_speed = fig.text(0.04, 0.12, "", color="white", fontsize=26, fontweight="bold")
    fig.text(0.04, 0.05, "km/h", color="#aaa", fontsize=11)
    clock = fig.text(0.04, 0.19, "", color="#aaa", fontsize=10)

    def bar(rect, label, color):
        b = fig.add_axes(rect, facecolor="#222")
        b.set_xlim(0, 100); b.set_ylim(0, 1); b.set_yticks([])
        b.set_xticks([0, 50, 100]); b.tick_params(colors="#aaa", labelsize=8)
        for s in b.spines.values(): s.set_visible(False)
        art = b.barh([0.5], [0], height=0.8, color=color)[0]
        b.text(2, 0.5, label, color="white", va="center", fontsize=10, fontweight="bold")
        return art

    thr_bar = bar([0.36, 0.12, 0.58, 0.05], "GAS", "#2ecc71")
    brk_bar = bar([0.36, 0.04, 0.58, 0.05], "REM", "#e74c3c")

    def update(i):
        ax.set_xlim(cx[i] - window, cx[i] + window)
        ax.set_ylim(cy[i] - window * 0.8, cy[i] + window * 0.8)
        j = max(0, i - trail_n)
        trail.set_data(xn[j:i + 1], yn[j:i + 1])
        if real:
            c, s = np.cos(heading[i]), np.sin(heading[i])
            Rm = np.array([[c, -s], [s, c]])
            for p, b in zip(patches, base):
                p.set_xy(b @ Rm.T + [xn[i], yn[i]])
        else:
            car.set_data([xn[i]], [yn[i]])
            car.set_marker((3, 0, np.degrees(heading[i]) - 90))
        hud_speed.set_text(f"{vn[i]:3.0f}")
        thr_bar.set_width(thn[i]); brk_bar.set_width(brn[i])
        clock.set_text(f"{tn[i] + t_start:5.1f} s")

    anim = FuncAnimation(fig, update, frames=len(tn), interval=1000 / fps, blit=False)
    if out is not None:
        if out.endswith(".gif"):
            anim.save(out, writer=PillowWriter(fps=fps))
        else:
            try:
                import imageio_ffmpeg
                matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError:
                pass
            anim.save(out, writer=FFMpegWriter(fps=fps, bitrate=3000))
        plt.close(fig)
        print(f"Opgeslagen: {out} ({len(tn)} frames)")
    return anim