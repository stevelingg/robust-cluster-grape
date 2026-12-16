# robust-cluster-grape

Gate-based preparation of 1D cluster states with two-qubit gates made robust
to static coupling errors by ensemble GRAPE. Convention and comparison target:
Stefanescu et al., "Robust implicit quantum control of interacting spin chains",
PRA 2025 (arXiv:2412.05656).

## Layout

    robust_cluster/   library: pure functions, no file I/O
      core.py         Paulis, C^(X), H_C, chain simulator, figures of merit
      grape.py        propagation, ensemble cost, gradient, optimiser wrapper
      provenance.py   run IDs, git/env capture, seeds, save/load  (implemented)
    configs/          one YAML per experiment (E1-E5)
    run.py            python run.py configs/<file>.yaml
    runs/             output, one folder per run (git-ignored)
    analysis/         plotting scripts; each figure records the run IDs it used
    tests/            analytic checks; must pass before trusting any run

## Workflow

    pip install -e .            # or: pip install -r requirements.txt
    pytest                      # the specs in tests/ fail until you implement the stubs
    python run.py configs/e1_benchmark.yaml
    python run.py configs/e1_benchmark.yaml --allow-dirty   # only for quick experiments

Each run writes `runs/<experiment>/<run_id>/` containing
`config.yaml`, `meta.json` (git commit, dirty flag and diff, versions, host,
times, seeds), `results.npz`, `summary.json` and `log.txt`.
The run ID is a hash of the config, so an identical config is detected as a rerun.

## Experiments

| ID | Config                 | Question                                              |
|----|------------------------|-------------------------------------------------------|
| E1 | e1_benchmark.yaml      | Analytic J0(dg) and its ensemble mean                 |
| E2 | e2_grape_T_scan.yaml   | Best robust gate infidelity vs gate time T            |
| E3 | e3_validation.yaml     | Mean / worst case on fresh samples vs benchmark       |
| E4 | e4_bounds_bins.yaml    | Sensitivity to amplitude cap and bins per T_g         |
| E5 | e5_chain.yaml          | Cluster-state infidelity vs N for analytical and
GRAPE-optimised gates, with comparison against RIQC.  |
