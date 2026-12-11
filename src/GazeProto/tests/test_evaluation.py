"""MMSE contrast guards."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from baseline import metrics as bm

from GazeProto import evaluation


def _frames(seeds_in_mmse: list[int], seeds_all: list[int]):
    subjects = np.array([f"s{i}" for i in range(12)])
    y = np.array([0, 1] * 6)
    sessions = np.array([f"x{i}" for i in range(12)])
    rng = np.random.default_rng(0)
    rows = [{"seed": s, "threshold_variant": "youden", "session_id": sessions[i],
             "subject_id": subjects[i], "y_true": y[i], "prob": rng.random()}
            for s in seeds_all for i in range(12)]
    pred = pd.DataFrame(rows)
    mmse = pd.DataFrame({"session_id": sessions, "subject_id": subjects, "y_true": y,
                         "prob": rng.random(12)})
    pred = pred[~((pred["seed"].isin(set(seeds_all) - set(seeds_in_mmse)))
                  & pred["session_id"].isin(sessions))]
    extra = pd.DataFrame([{"seed": s, "threshold_variant": "youden", "session_id": f"other{s}",
                           "subject_id": "o", "y_true": 0, "prob": 0.1}
                          for s in set(seeds_all) - set(seeds_in_mmse)])
    return pd.concat([pred, extra], ignore_index=True), mmse, bm.draws_from_predictions(
        subjects, y, 20, 1)


def test_mmse_contrast_ok_with_matching_seed_count():
    pred, mmse, draws = _frames([0, 1], [0, 1])
    table = evaluation.mmse_contrast_table(pred, mmse, draws, "gazeproto")
    assert table["n_seeds"].tolist() == [2]


def test_mmse_contrast_fails_when_a_seed_is_missing_on_the_subset():
    pred, mmse, draws = _frames([0], [0, 1])
    with pytest.raises(ValueError, match="expected 2 seeds"):
        evaluation.mmse_contrast_table(pred, mmse, draws, "gazeproto")


def test_result_rows_use_ensemble_probabilities_and_inner_oof_thresholds():
    from types import SimpleNamespace
    thr_cfg = {"primary": "youden", "variants": {"youden": {"rule": "youden"}}}
    r = SimpleNamespace(seed=0, outer=0, train_idx=np.arange(6), test_idx=np.array([6, 7]),
                        oof=np.array([.1, .2, .7, .9, .3, .8]),
                        prob_ensemble=np.array([.4, .5]), lr=1e-4, weight_decay=1e-3, e_star=3,
                        stop_epoch=3, smoothed_best_auc=0.7, fold_aucs=[0.7])
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    sid = np.array([f"x{i}" for i in range(8)])
    rows = evaluation.result_rows(r, y, sid, sid, thr_cfg)
    assert [p["prob"] for p in rows["predictions"]] == [.4, .5]
    assert len(rows["selection"]) == 6 and rows["thresholds"][0]["primary"]
