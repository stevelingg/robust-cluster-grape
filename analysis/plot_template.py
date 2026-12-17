"""
Template for every figure: read runs, plot, stamp provenance, save.

    python analysis/plot_template.py
"""
from pathlib import Path

import matplotlib.pyplot as plt

from robust_cluster import provenance as prov

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"


def main():
    runs = prov.find_runs("e2_grape_T_scan")          # TODO: pick the runs this figure uses
    fig, ax = plt.subplots(figsize=(4, 3))
    # TODO: e.g. best summary["J_validate_mean"] per T_over_Tg vs the E1 benchmark line
    ax.set_xlabel(r"$T/T_g$")
    ax.set_ylabel(r"$\overline{\mathcal{J}}_{\rm gate}$")
    ax.set_yscale("log")
    prov.stamp_figure(fig, [r["meta"]["run_id"] for r in runs])
    FIG_DIR.mkdir(exist_ok=True)
    prov.save_figure(fig, FIG_DIR / "e2_T_scan.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
