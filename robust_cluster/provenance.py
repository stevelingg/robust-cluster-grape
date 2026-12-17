"""
Run provenance: every run gets a folder that says exactly how it was made.

    runs/<experiment>/<run_id>/
        config.yaml    the config as run (after defaults)
        meta.json      git commit, dirty flag, versions, host, times, seeds
        git_diff.patch only if the working tree had uncommitted changes
        results.npz    raw arrays
        summary.json   headline numbers (for quick searching)
        log.txt        log of the run

The run ID is a short hash of the canonical config, so the same config always
maps to the same folder (signac-style).  This module is complete; the physics
code never imports it.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"


# --------------------------------------------------------------------------- config
def load_config(path: str | Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def run_id(config: dict, length: int = 10) -> str:
    """
    Hash of the canonical JSON of the config (key order does not matter).
    """
    canon = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode()).hexdigest()[:length]


# --------------------------------------------------------------------------- environment
def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_state() -> dict:
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "is_repo": commit is not None,
    }


def environment() -> dict:
    import scipy
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "machine": platform.node(),
        "argv": sys.argv,
    }


# --------------------------------------------------------------------------- seeds
def seed_streams(master_seed: int, names: list[str]) -> dict[str, np.random.Generator]:
    """
    Independent RNG streams from one master seed (NumPy SeedSequence.spawn).

    Use one stream per source of randomness, e.g.
        rngs = seed_streams(cfg["seed"], ["init", "train", "validate"])
    so changing how many training draws you make never changes the validation set.
    """
    children = np.random.SeedSequence(master_seed).spawn(len(names))
    return {name: np.random.default_rng(ss) for name, ss in zip(names, children)}


# --------------------------------------------------------------------------- run folder
class Run:
    """
    Context manager around one run.

        with Run(cfg, allow_dirty=False) as run:
            ...
            run.save_arrays(u_opt=u, cost_history=h)
            run.save_summary(J_mean=..., J_worst=...)
    """

    def __init__(self, config: dict, allow_dirty: bool = False, overwrite: bool = False,
                 runs_dir: Path = RUNS_DIR):
        self.config = config
        self.id = run_id(config)
        self.path = Path(runs_dir) / config["experiment"] / self.id
        self.allow_dirty = allow_dirty
        self.overwrite = overwrite
        self.meta: dict = {}

    # -- lifecycle
    def __enter__(self) -> "Run":
        prior = self.path / "meta.json"
        prior_failed = prior.exists() and json.loads(prior.read_text()).get("status") == "failed"
        if prior.exists() and not (self.overwrite or prior_failed):
            raise FileExistsError(f"run {self.id} already exists at {self.path} "
                                  "(same config). Use overwrite=True or change the config.")
        git = git_state()
        if git["dirty"] and not self.allow_dirty:
            raise RuntimeError("Working tree has uncommitted changes. Commit first, "
                               "or pass allow_dirty=True (the diff is then saved).")
        self.path.mkdir(parents=True, exist_ok=True)
        if git["dirty"]:
            (self.path / "git_diff.patch").write_text(_git("diff", "HEAD") or "")
        with open(self.path / "config.yaml", "w") as fh:
            yaml.safe_dump(self.config, fh, sort_keys=False)
        self.meta = {
            "run_id": self.id,
            "experiment": self.config["experiment"],
            "status": "running",
            "start": _now(),
            "git": git,
            "env": environment(),
            "seed": self.config.get("seed"),
        }
        self._write_meta()
        self.log = self._make_logger()
        self.log.info("run %s started -> %s", self.id, self.path)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.meta["end"] = _now()
        self.meta["status"] = "failed" if exc_type else "finished"
        if exc_type:
            self.meta["error"] = f"{exc_type.__name__}: {exc}"
            self.log.exception("run failed")
        else:
            self.log.info("run finished")
        self._write_meta()
        for h in list(self.log.handlers):
            h.close()
            self.log.removeHandler(h)
        return False  # never swallow exceptions

    # -- outputs
    def save_arrays(self, **arrays) -> None:
        """
        Write results.npz (merges with arrays already saved in this run).
        """
        f = self.path / "results.npz"
        existing = dict(np.load(f)) if f.exists() else {}
        existing.update({k: np.asarray(v) for k, v in arrays.items()})
        np.savez_compressed(f, **existing)

    def save_summary(self, **values) -> None:
        """
        Write summary.json (headline scalars, JSON-serialisable).
        """
        f = self.path / "summary.json"
        summ = json.loads(f.read_text()) if f.exists() else {}
        summ.update({k: _jsonable(v) for k, v in values.items()})
        f.write_text(json.dumps(summ, indent=2))

    def add_meta(self, **values) -> None:
        """
        Extra metadata, e.g. diagnostics such as max unitarity error.
        """
        self.meta.update({k: _jsonable(v) for k, v in values.items()})
        self._write_meta()

    # -- internals
    def _write_meta(self) -> None:
        (self.path / "meta.json").write_text(json.dumps(self.meta, indent=2, default=str))

    def _make_logger(self) -> logging.Logger:
        log = logging.getLogger(f"run.{self.id}")
        log.setLevel(logging.INFO)
        log.propagate = False
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for h in (logging.FileHandler(self.path / "log.txt"), logging.StreamHandler()):
            h.setFormatter(fmt)
            log.addHandler(h)
        return log


# --------------------------------------------------------------------------- reading runs back
def load_run(path: str | Path) -> dict:
    """
    Everything in a run folder as one dict (for analysis scripts).
    """
    p = Path(path)
    out = {"path": p, "config": load_config(p / "config.yaml"),
           "meta": json.loads((p / "meta.json").read_text())}
    if (p / "summary.json").exists():
        out["summary"] = json.loads((p / "summary.json").read_text())
    if (p / "results.npz").exists():
        out["arrays"] = dict(np.load(p / "results.npz"))
    return out


def find_runs(experiment: str, runs_dir: Path = RUNS_DIR, status: str = "finished", **match) -> list[dict]:
    """
    All runs of an experiment whose config matches `match` on top-level keys,
    e.g. find_runs("e2_grape_T_scan", T_over_Tg=3).
    """
    found = []
    for meta in sorted((Path(runs_dir) / experiment).glob("*/meta.json")):
        run = load_run(meta.parent)
        if status and run["meta"].get("status") != status:
            continue
        if all(run["config"].get(k) == v for k, v in match.items()):
            found.append(run)
    return found


def stamp_figure(fig, run_ids: list[str], note: str = "") -> None:
    """
    Record provenance on a matplotlib figure (saved into PNG/PDF metadata)
    and in a small footer, so every figure points back to its runs.
    """
    git = git_state()
    text = f"runs: {', '.join(run_ids)} | analysis commit: {(git['commit'] or 'none')[:10]}"
    text += " (dirty)" if git["dirty"] else ""
    fig.text(0.01, 0.005, text + (f" | {note}" if note else ""), fontsize=5, alpha=0.6)
    fig._provenance = {"runs": run_ids, "analysis_commit": git["commit"], "note": note}


def save_figure(fig, path: str | Path, **kwargs) -> None:
    """
    fig.savefig with the provenance stamped into the file metadata.
    """
    prov = getattr(fig, "_provenance", {})
    suffix = str(path).rsplit(".", 1)[-1].lower()
    key = {"png": "Description", "pdf": "Subject"}.get(suffix)
    meta = {key: json.dumps(prov)} if key else None
    fig.savefig(path, metadata=meta, **kwargs)


# --------------------------------------------------------------------------- helpers
def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _jsonable(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v
