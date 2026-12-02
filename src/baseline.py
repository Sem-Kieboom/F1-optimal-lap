import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

G = 9.81


class Car:
    def __init__(self, p):
        self.m, self.P, self.rho = p["mass_kg"], p["power_w"], p["rho"]
        self.cd_a, self.cl_a = p["cd_a"], p["cl_a"]
        self.mu_lat, self.mu_brake, self.mu_accel = p["mu_lat"], p["mu_brake"], p["mu_accel"]
        self.v_top = (2 * self.P / (self.rho * self.cd_a)) ** (1 / 3)      

    def drag(self, v):
        return 0.5 * self.rho * self.cd_a * v * v

    def normal(self, v):                                                     
        return self.m * G + 0.5 * self.rho * self.cl_a * v * v

    def v_lat_limit(self, kappa):
        """Hoogste snelheid in een bocht met kromming kappa (zijwaartse limiet, inclusief neerwaartse kracht)."""
        k = abs(kappa)
        aero = self.mu_lat * self.rho * self.cl_a / (2 * self.m)
        den = k - aero
        v = np.where(den > 1e-9, np.sqrt(self.mu_lat * G / np.maximum(den, 1e-9)), self.v_top)
        return np.minimum(v, self.v_top)

    def _f(self, v, kappa):
        """Hoeveel van de grip er na de bocht overblijft voor langskrachten (friction circle)."""
        a_lat_max = self.mu_lat * self.normal(v) / self.m
        return np.sqrt(np.clip(1 - (v * v * abs(kappa) / a_lat_max) ** 2, 0, 1))

    def f_drive(self, v, kappa):
        return np.minimum(self.P / max(v, 1.0), self.mu_accel * self.normal(v) * self._f(v, kappa))

    def f_brake(self, v, kappa):
        return self.mu_brake * self.normal(v) * self._f(v, kappa)

    def accel(self, v, kappa):
        return (self.f_drive(v, kappa) - self.drag(v)) / self.m

    def decel(self, v, kappa):
        return (self.f_brake(v, kappa) + self.drag(v)) / self.m


def solve(kappa, ds, car):
    """Vooruit-achteruit over drie rondes achter elkaar; de middelste ronde is de gesloten oplossing."""
    n = len(kappa)
    k3, ds3 = np.tile(kappa, 3), np.tile(ds, 3)
    v_lim = car.v_lat_limit(k3)
    v = v_lim.copy()
    v[0] = min(v_lim[0], 30.0)
    for i in range(len(k3) - 1):                                              
        v2 = v[i] ** 2 + 2 * car.accel(v[i], k3[i]) * ds3[i]
        v[i + 1] = min(np.sqrt(max(v2, 0.0)), v_lim[i + 1])
    for i in range(len(k3) - 2, -1, -1):                                      
        v2 = v[i + 1] ** 2 + 2 * car.decel(v[i + 1], k3[i + 1]) * ds3[i]
        v[i] = min(v[i], np.sqrt(v2))
    return v[n:2 * n], v_lim[n:2 * n]


def main(params_path, track_path, out_dir):
    with open(params_path) as f:
        p = yaml.safe_load(f)
    car = Car(p)
    T = pd.read_csv(track_path)
    C = T[["x_m", "y_m"]].to_numpy()
    ds = np.hypot(*(np.roll(C, -1, axis=0) - C).T)                           
    sigma = p["curvature_smooth_m"] / np.mean(ds)
    kappa = gaussian_filter1d(T.curvature_1pm.to_numpy(), sigma, mode="wrap")

    v, v_lim = solve(kappa, ds, car)
    v_next = np.roll(v, -1)
    dt = 2 * ds / (v + v_next)
    t = np.r_[0, np.cumsum(dt)[:-1]]
    lap_time = dt.sum()

    a_long = (v_next ** 2 - v ** 2) / (2 * ds)
    a_lat = v * v * kappa
    f_tyre = car.m * a_long + car.drag(v)                                     
    fd = np.array([car.f_drive(vi, ki) for vi, ki in zip(v, kappa)])
    fb = np.array([car.f_brake(vi, ki) for vi, ki in zip(v, kappa)])
    throttle = np.clip(np.divide(np.maximum(f_tyre, 0), fd, out=np.zeros_like(fd), where=fd > 1), 0, 1) * 100
    brake = np.clip(np.divide(np.maximum(-f_tyre, 0), fb, out=np.zeros_like(fb), where=fb > 1), 0, 1) * 100

    out = pd.DataFrame({
        "t_s": t, "s_m": T.s_m, "x_m": T.x_m, "y_m": T.y_m,
        "v_ms": v, "v_kmh": v * 3.6, "v_lat_limit_kmh": v_lim * 3.6,
        "a_long_ms2": a_long, "a_lat_ms2": a_lat,
        "throttle_pct": throttle, "brake_pct": brake, "lap_time_s": lap_time})
    out_dir = Path(out_dir)
    out.to_csv(out_dir / "baseline_profile.csv", index=False)

    length = ds.sum()
    print(f"Baanlengte {length:.0f} m, topsnelheid (model) {car.v_top * 3.6:.0f} km/h")
    print(f"Baseline rondetijd: {lap_time:.2f} s  (gemiddeld {length / lap_time * 3.6:.0f} km/h)")
    print(f"Snelheid: min {v.min() * 3.6:.0f} km/h, max {v.max() * 3.6:.0f} km/h")
    print(f"Maximaal remmen {-a_long.min() / G:.1f} g, maximaal accelereren {a_long.max() / G:.1f} g, "
          f"maximaal zijwaarts {np.abs(a_lat).max() / G:.1f} g")
    full_brake = (brake > 95).mean() * 100
    full_gas = (throttle > 95).mean() * 100
    print(f"Op vol gas {full_gas:.0f}% van de baan, vol remmen {full_brake:.0f}%")

    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    sc = ax[0, 0].scatter(out.x_m, out.y_m, c=out.v_kmh, s=3, cmap="plasma")
    ax[0, 0].set_aspect("equal"); ax[0, 0].set_title(f"Baseline: snelheid (km/h), rondetijd {lap_time:.1f} s")
    fig.colorbar(sc, ax=ax[0, 0])
    ax[0, 1].plot(out.s_m, out.v_kmh, label="baseline")
    ax[0, 1].plot(out.s_m, out.v_lat_limit_kmh, "--", color="gray", lw=0.8, label="bochtlimiet")
    ax[0, 1].set_ylim(0, car.v_top * 3.6 * 1.05)
    ax[0, 1].set_xlabel("afstand (m)"); ax[0, 1].set_ylabel("km/h"); ax[0, 1].legend()
    ax[0, 1].set_title("Snelheidsprofiel")
    ax[1, 0].plot(out.s_m, out.throttle_pct, color="#2ecc71", label="gas")
    ax[1, 0].plot(out.s_m, out.brake_pct, color="#e74c3c", label="rem")
    ax[1, 0].set_xlabel("afstand (m)"); ax[1, 0].set_ylabel("%"); ax[1, 0].legend()
    ax[1, 0].set_title("Gas en rem (afgeleid uit het model)")
    ax[1, 1].scatter(a_lat / G, a_long / G, s=3)
    ax[1, 1].set_xlabel("zijwaartse g"); ax[1, 1].set_ylabel("langs g (plus = versnellen)")
    ax[1, 1].set_title("Friction circle van de baseline"); ax[1, 1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_dir / "baseline.png", dpi=120)
    print(f"Opgeslagen: {out_dir / 'baseline_profile.csv'} en {out_dir / 'baseline.png'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--track", default="data/processed/track_final.csv")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    main(a.params, a.track, a.out)