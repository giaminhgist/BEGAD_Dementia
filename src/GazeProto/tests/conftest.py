"""Shared fixtures: make the package importable and build a small synthetic BEGAD dataset."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PACKAGE_PARENT = Path(__file__).resolve().parents[1]   # src/GazeProto
for path in (PACKAGE_PARENT, PACKAGE_PARENT.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from baseline.data import make_folds  # noqa: E402

TASKS = ("KD_demo", "KD_1", "KD_2", "KD_3", "lukeminen_harj", "lukeminen_1")
COMMONS = ("total_duration_s", "total_fixation_count", "fix_amp_coupling",
           "pupil_median_mm", "kd_card_movement_similarity")
FAMILY_NAMES = [f"feat{f:02d}" for f in range(20)]
FEATURE_NAMES = [f"{f}__{t}" for f in FAMILY_NAMES for t in TASKS] + list(COMMONS)
META = ["session_id", "subject_id", "visit", "group", "group_code", "used_in_analysis"]

REAL_CONFIG = PACKAGE_PARENT / "config.yaml"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def synthetic_frame(n_subjects: int = 32, seed: int = 0, signal: float = 0.8,
                    n_nan: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_subjects):
        code = 0 if s < n_subjects // 2 else 1 + (s % 2)
        for v in range(2 if s % 5 == 0 else 1):
            feats = rng.normal(size=125)
            feats[:30] += signal * (code > 0)
            rows.append({"session_id": f"S{s:03d}_v{v}", "subject_id": f"S{s:03d}",
                         "visit": "baseline" if v == 0 else "followup",
                         "group": ["CN", "MCI", "AD"][code], "group_code": code,
                         "used_in_analysis": True,
                         **dict(zip(FEATURE_NAMES, feats))})
    frame = pd.DataFrame(rows)
    flat = frame[FEATURE_NAMES].to_numpy().copy()
    flat.reshape(-1)[rng.choice(flat.size, n_nan, replace=False)] = np.nan
    frame[FEATURE_NAMES] = flat
    return frame


def write_dataset(tmp_path: Path, frame: pd.DataFrame) -> dict:
    labels = frame["group_code"].isin([1, 2]).to_numpy(dtype=int)
    groups = pd.factorize(frame["subject_id"])[0]
    folds = make_folds(labels, groups, 4, 4, seed=42)
    outer = np.zeros(len(frame), dtype=int)
    for k, (_, test) in enumerate(folds.outer):
        outer[test] = k
    pd.DataFrame({"session_id": frame["session_id"], "subject_id": frame["subject_id"],
                  "y": labels, "outer_fold": outer}).to_csv(tmp_path / "outer.csv", index=False)
    inner_rows = []
    for k, splits in enumerate(folds.inner):
        train = folds.outer[k][0]
        for j, (_, test_local) in enumerate(splits):
            for local in test_local:
                inner_rows.append({"outer_fold": k, "inner_fold": j,
                                   "session_id": frame["session_id"].iloc[train[local]]})
    pd.DataFrame(inner_rows).to_csv(tmp_path / "inner.csv", index=False)
    frame.to_csv(tmp_path / "features.csv", index=False)
    pd.DataFrame({"name": FEATURE_NAMES}).to_csv(tmp_path / "dictionary.csv", index=False)
    mmse = np.where(labels == 1, 26.0, 29.5) + np.arange(len(frame)) % 3 - 1
    pd.DataFrame({"session_id": frame["session_id"], "mmse": mmse}).to_csv(
        tmp_path / "participants.csv", index=False)
    (tmp_path / "seeds.yaml").write_text(yaml.safe_dump({"seeds": [0, 1, 7]}))
    return {"frame": frame, "labels": labels, "folds": folds}


def synthetic_config(tmp_path: Path) -> dict:
    cfg = yaml.safe_load(REAL_CONFIG.read_text())
    cfg["data_path"] = str(tmp_path / "features.csv")
    cfg["dictionary_path"] = str(tmp_path / "dictionary.csv")
    cfg["folds"] = {"outer": str(tmp_path / "outer.csv"), "inner": str(tmp_path / "inner.csv")}
    cfg["seeds_file"] = str(tmp_path / "seeds.yaml")
    cfg["output_root"] = str(tmp_path / "out")
    cfg["clinical"]["source_path"] = str(tmp_path / "participants.csv")
    cfg["bootstrap"]["n"] = 30
    cfg["smoke"] = {"seeds": 1, "bootstrap_n": 10}
    pf = cfg["gazeproto"]
    pf["training"].update(max_epochs=3, min_epochs=2, patience=2)
    pf["episode"].update(k_support=3, q_query=3, q_min=2, k_min=2,
                         episodes_per_epoch=2)
    return cfg


@pytest.fixture
def small_pcfg() -> dict:
    """The real gazeproto block shrunk for speed (same architecture)."""
    pf = copy.deepcopy(yaml.safe_load(REAL_CONFIG.read_text())["gazeproto"])
    pf["training"].update(max_epochs=4, min_epochs=2, patience=2)
    pf["episode"].update(k_support=3, q_query=3, q_min=2, k_min=2,
                         episodes_per_epoch=2)
    return pf


@pytest.fixture
def synthetic(tmp_path):
    frame = synthetic_frame()
    info = write_dataset(tmp_path, frame)
    cfg = synthetic_config(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return {**info, "feature_names": FEATURE_NAMES, "cfg": cfg, "config_path": config_path, "tmp_path": tmp_path}


@pytest.fixture(scope="session")
def real_config_path() -> Path:
    return REAL_CONFIG


@pytest.fixture(scope="session")
def real_cfg() -> dict:
    return yaml.safe_load(REAL_CONFIG.read_text())


@pytest.fixture
def real_pcfg(real_cfg) -> dict:
    return copy.deepcopy(real_cfg["gazeproto"])
