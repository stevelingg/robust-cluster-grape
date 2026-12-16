"""Single entry point:  python run.py configs/<experiment>.yaml [--allow-dirty] [--overwrite]

Sweeps: a config may contain a `sweep:` block, e.g.
    sweep: {T_over_Tg: [1, 2, 3, 5, 9], seed: [0, 1, 2]}
run.py expands it into one run per combination; each gets its own run ID.
"""
import argparse
import copy
import itertools

import numpy as np

import matplotlib.pyplot as plt

from robust_cluster import core
from robust_cluster import provenance as prov


# --------------------------------------------------------------------------- experiments
# Each experiment takes (config, run) and saves its own outputs through `run`.
# The physics lives in robust_cluster/; these functions only wire config -> library -> run.

def e1_benchmark(cfg, run):
    """
    Analytic J0(dg) on a grid, plus its ensemble mean (closed form vs Monte Carlo).
    """
    delta = cfg["model"]["delta"]
    grid_points = cfg["grid_points"]
    mc_samples = cfg["mc_samples"] # Number of Monte Carlo samples drawn
    seed = cfg["seed"]
    
    # J against delta for plotting
    delta_grid = np.linspace(-delta, delta, grid_points)
    J_grid = core.analytic_infidelity(delta_grid)
    
    # Numerical J bar value
    J_bar = core.analytic_ensemble_infidelity(delta)
    
    # Monte Carlo verification of the analytical integral for J bar
    rngs = prov.seed_streams(seed, ["mc"])
    rng = rngs["mc"]
    
    samples = rng.uniform(-delta, delta, mc_samples)
    J_mc = core.analytic_infidelity(samples)
    J_mc_bar = np.mean(J_mc)
    
    absolute_error = abs(J_bar - J_mc_bar)
    mc_standard_error = np.std(J_mc, ddof=1) / np.sqrt(mc_samples)
    
    # Saving the results
    run.save_arrays(
        delta_grid=delta_grid,
        J_grid=J_grid,
        J_bar=J_bar,
        samples=samples,
        J_mc=J_mc,
        J_mc_bar=J_mc_bar,
        absolute_error=absolute_error,
        mc_standard_error=mc_standard_error
    )


def e2_grape(cfg, run):
    """
    Robust GRAPE for one gate at the configured T.
    
    TODO: rngs = prov.seed_streams(cfg["seed"], ["init", "train", "validate"])
          build GateProblem, initial controls, optimise, then save u_opt, cost history
          and validation infidelities on a fresh ensemble.
    """
    raise NotImplementedError


def e3_validation(cfg, run):
    """
    Load the E2 runs named in cfg["source_runs"] and evaluate them on fresh samples
    and on a dense dg grid (mean and worst case).
    """
    raise NotImplementedError


def e4_bounds_bins(cfg, run):
    """
    Same as E2 with an amplitude cap / different bins per T_g.  Can reuse e2_grape.
    """
    raise NotImplementedError


def e5_chain(cfg, run):
    """
    Apply the chosen gate (analytic or a GRAPE run)
    on every bond with independent coupling errors
    dg_j, for each N.

    Save individual and ensemble-averaged state
    infidelities as a function of chain length.
    """
    raise NotImplementedError


EXPERIMENTS = {
    "e1_benchmark": e1_benchmark,
    "e2_grape_T_scan": e2_grape,
    "e3_validation": e3_validation,
    "e4_bounds_bins": e4_bounds_bins,
    "e5_chain": e5_chain,
}


# --------------------------------------------------------------------------- driver
def expand_sweep(cfg: dict) -> list[dict]:
    sweep = cfg.pop("sweep", None)
    if not sweep:
        return [cfg]
    keys = list(sweep)
    out = []
    for values in itertools.product(*(sweep[k] for k in keys)):
        c = copy.deepcopy(cfg)
        c.update(dict(zip(keys, values)))
        out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes (diff is saved)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing run with the same config")
    args = ap.parse_args()

    base = prov.load_config(args.config)
    fn = EXPERIMENTS[base["experiment"]]
    for cfg in expand_sweep(base):
        with prov.Run(cfg, allow_dirty=args.allow_dirty, overwrite=args.overwrite) as run:
            fn(cfg, run)


if __name__ == "__main__":
    main()
