"""The provenance helper is implemented, so these pass now."""
import json

import numpy as np
import pytest

from robust_cluster import provenance as prov


def test_run_id_ignores_key_order():
    assert prov.run_id({"a": 1, "b": {"c": 2}}) == prov.run_id({"b": {"c": 2}, "a": 1})
    assert prov.run_id({"a": 1}) != prov.run_id({"a": 2})


def test_seed_streams_are_reproducible_and_independent():
    a = prov.seed_streams(7, ["init", "train"])
    b = prov.seed_streams(7, ["init", "train"])
    assert np.array_equal(a["train"].random(5), b["train"].random(5))
    assert not np.array_equal(prov.seed_streams(7, ["init", "train"])["init"].random(5),
                              prov.seed_streams(7, ["init", "train"])["train"].random(5))


def test_run_folder_roundtrip(tmp_path):
    cfg = {"experiment": "demo", "seed": 3, "x": 1.5}
    with prov.Run(cfg, allow_dirty=True, runs_dir=tmp_path) as run:
        run.save_arrays(u=np.ones((4, 2)))
        run.save_summary(J=np.float64(1e-4))
    loaded = prov.load_run(run.path)
    assert loaded["meta"]["status"] == "finished"
    assert loaded["config"] == cfg
    assert loaded["summary"]["J"] == 1e-4
    assert loaded["arrays"]["u"].shape == (4, 2)
    assert prov.find_runs("demo", runs_dir=tmp_path, x=1.5)[0]["meta"]["run_id"] == run.id
    with pytest.raises(FileExistsError):
        with prov.Run(cfg, allow_dirty=True, runs_dir=tmp_path):
            pass


def test_failed_run_is_marked(tmp_path):
    cfg = {"experiment": "demo", "seed": 0}
    with pytest.raises(ValueError):
        with prov.Run(cfg, allow_dirty=True, runs_dir=tmp_path) as run:
            raise ValueError("boom")
    meta = json.loads((run.path / "meta.json").read_text())
    assert meta["status"] == "failed" and "boom" in meta["error"]
