"""Theoretical vs observed false-alarm probability for CA-, OS- and K-CFAR.

Monte-Carlo on target-free clutter images:
  * Gamma (speckle only) clutter, L = 1 and L = 4.4 (S1 IW GRDH ENL)
  * K-distributed clutter, L = 4.4, nu in {4, 1}  (spiky sea)
For each design Pfa the observed Pfa is the fraction of cells over threshold.

Expected outcome: CA and OS match the design in Gamma clutter (their alpha is exact for
that model); in K clutter both exceed the design Pfa (often by 10-100x), while K-CFAR
stays close to it. K-CFAR with the true nu ("oracle") isolates the error caused by
estimating nu from a finite window.

    python scripts/experiment_pfa.py --size 1500 --out outputs
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sarship.cfar import ca_cfar, k_cfar, native_available, os_cfar  # noqa: E402
from sarship.simulation import gamma_clutter, k_clutter  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=1500)
    ap.add_argument("--guard", type=int, default=4)
    ap.add_argument("--train", type=int, default=8)
    ap.add_argument("--shape-radius", type=int, default=30)
    ap.add_argument("--pfa", type=float, nargs="+", default=[1e-2, 1e-3, 1e-4])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    backend = "cpp" if native_available() else "numpy"
    rng = np.random.default_rng(a.seed)
    shp = (a.size, a.size)
    cases = [
        ("Gamma L=1", 1.0, np.inf),
        ("Gamma L=4.4", 4.4, np.inf),
        ("K nu=4, L=4.4", 4.4, 4.0),
        ("K nu=1, L=4.4", 4.4, 1.0),
    ]
    rows = []
    for name, L, nu in cases:
        img = gamma_clutter(shp, 1.0, L, rng) if np.isinf(nu) else k_clutter(shp, 1.0, nu, L, 0.0, rng)
        for pfa in a.pfa:
            common = dict(pfa=pfa, guard=a.guard, train=a.train, looks=L, min_valid_frac=1.0)
            dets = {
                "CA-CFAR": lambda: ca_cfar(img, backend=backend, **common),
                "OS-CFAR": lambda: os_cfar(img, backend=backend, **common),
                "K-CFAR": lambda: k_cfar(img, shape_radius=a.shape_radius, two_pass=False, **common),
                "K-CFAR (oracle nu)": lambda: k_cfar(img, two_pass=False,
                                                    nu_fixed=(nu if np.isfinite(nu) else 1e3), **common),
            }
            for dname, fn in dets.items():
                t = time.perf_counter()
                res = fn()
                dt = time.perf_counter() - t
                obs, n = res.empirical_pfa()
                rows.append(dict(clutter=name, detector=dname, pfa_design=pfa, pfa_observed=obs,
                                 ratio=obs / pfa, cells=n, seconds=round(dt, 3)))
                print(f"{name:15s} {dname:20s} design={pfa:.0e} observed={obs:.2e} "
                      f"ratio={obs / pfa:6.2f}  ({dt:.2f}s, n={n})")

    csv_path = os.path.join(a.out, "pfa_experiment.csv")
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    md = ["| Clutter | Detector | Pfa design | Pfa observed | observed/design |",
          "|---|---|---|---|---|"]
    md += [f"| {r['clutter']} | {r['detector']} | {r['pfa_design']:.0e} | {r['pfa_observed']:.2e} | "
           f"{r['ratio']:.2f} |" for r in rows]
    with open(os.path.join(a.out, "pfa_experiment.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    fig, axes = plt.subplots(1, len(cases), figsize=(4.2 * len(cases), 4), sharey=True)
    markers = {"CA-CFAR": "o", "OS-CFAR": "s", "K-CFAR": "^", "K-CFAR (oracle nu)": "v"}
    for ax, (name, *_r) in zip(axes, cases):
        lim = [min(a.pfa) / 3, max(a.pfa) * 30]
        ax.plot(lim, lim, "k--", lw=1, label="observed = design")
        for d, mk in markers.items():
            sel = [r for r in rows if r["clutter"] == name and r["detector"] == d]
            ax.loglog([r["pfa_design"] for r in sel], [max(r["pfa_observed"], 1e-7) for r in sel],
                      marker=mk, label=d)
        ax.set_title(name)
        ax.set_xlabel("design Pfa")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("observed Pfa")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "pfa_experiment.png"), dpi=130)
    print("wrote", csv_path)


if __name__ == "__main__":
    main()
