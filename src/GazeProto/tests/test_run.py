"""End-to-end synthetic run: artifacts, schema, determinism, CLI seed resolution."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from GazeProto import run as gp_run


def run_exp(synthetic, name, **kw):
    return gp_run.run_experiment(synthetic["config_path"], exp_name=name, smoke=True, **kw)


def test_resolve_seeds_priority(synthetic):
    cfg = gp_run.load_config(synthetic["config_path"])
    assert gp_run.resolve_seeds(cfg, None) == ([0, 1, 7], "seeds_file")
    assert gp_run.resolve_seeds(cfg, [3, 4]) == ([3, 4], "cli")


def test_army_seed_env_does_not_change_seed_list(synthetic, monkeypatch):
    cfg = gp_run.load_config(synthetic["config_path"])
    before = gp_run.resolve_seeds(cfg, None)
    monkeypatch.setenv("ARMY_SEED", "5")
    assert gp_run.resolve_seeds(cfg, None) == before == ([0, 1, 7], "seeds_file")
    assert gp_run.resolve_seeds(cfg, [3, 4]) == ([3, 4], "cli")
    exp = run_exp(synthetic, "env")            # smoke run keeps the seeds-file seed, full protocol
    assert yaml.safe_load((exp / "seeds.yaml").read_text())["seeds"] == [0]
    assert (exp / "summary_all.csv").exists()


def test_real_config_loads_and_points_at_real_files(real_config_path, repo_root):
    cfg = gp_run.load_config(real_config_path)
    assert cfg["output_root"] == repo_root / "output/GazeProto"
    assert cfg["folds"]["outer"].exists() and cfg["data_path"].exists()
    seeds, _ = gp_run.resolve_seeds(cfg, None)
    assert len(seeds) == 30


def test_end_to_end_artifacts(synthetic):
    exp = run_exp(synthetic, "e2e")
    for name in ["summary_all.csv", "mmse_contrasts.csv", "proto_diagnostics.csv",
                 "epoch_trace.csv", "seeds.yaml", "config.yaml", "bootstrap_draws.npz"]:
        assert (exp / name).exists(), name
    model = exp / "gazeproto"
    for name in ["predictions.csv", "thresholds.csv", "best_params.csv",
                 "metrics_per_seed.csv", "summary.csv", "selection/oof.csv"]:
        assert (model / name).exists(), name
    n = len(synthetic["frame"])
    pred = pd.read_csv(model / "predictions.csv")
    assert len(pred) == 2 * n                                # 1 seed x 2 threshold rules
    assert set(pred["threshold_variant"]) == {"youden", "constrained"}
    for variant, part in pred.groupby("threshold_variant"):
        assert part["session_id"].nunique() == n             # every session tested once
        assert np.array_equal(part["y_pred"], (part["prob"] >= part["threshold"]).astype(int))
    oof = pd.read_csv(model / "selection/oof.csv")
    assert oof["prob"].between(0, 1).all() and len(oof) == 3 * n   # each session is outer-train in 3 of 4 folds
    summary = pd.read_csv(model / "summary.csv")
    assert {"test_auc", "test_ppv", "test_npv", "val_auc"} <= set(summary["metric"])
    assert (summary["n_seeds"] == 1).all()
    contrasts = pd.read_csv(exp / "mmse_contrasts.csv")
    assert len(contrasts) == 2 and contrasts["delta"].notna().all()
    diag = pd.read_csv(exp / "proto_diagnostics.csv")
    assert list(diag.columns[:5]) == ["seed", "outer", "inner", "lr", "weight_decay"]
    assert len(diag) == 4 * 4                                # 4 inner fits per outer fold
    assert sorted(diag["inner"].unique()) == [0, 1, 2, 3]
    assert {"embedding_collapse_fraction", "n_zero_prototypes", "dropped_episodes",
            "k_eff_mean", "q_eff_mean", "tau", "alpha", "e_star", "stop_epoch",
            "smoothed_best_auc", "val_auc_at_estar"} <= set(diag)
    assert (diag["lr"] == 1e-4).all() and (diag["weight_decay"] == 1e-3).all()
    assert diag["tau"].between(0.25 - 1e-6, 1.0 + 1e-6).all() and (diag["alpha"] > 0).all()
    for outer, group in diag.groupby("outer"):                # one shared e* per outer fold
        assert group["e_star"].nunique() == 1
    trace = pd.read_csv(exp / "epoch_trace.csv")
    assert {"train_loss", "val_auc", "val_ce", "tau", "alpha", "mean_auc", "smoothed_auc",
            "lr"} <= set(trace)
    params = json.loads(pd.read_csv(model / "best_params.csv")["params_json"].iloc[0])
    assert {"lr", "weight_decay", "e_star", "stop_epoch"} <= set(params)
    models = sorted((exp / "models" / "seed_0").glob("outer_*/*.pt"))
    assert len(models) == 4 * 4
    payload = torch.load(models[0], weights_only=False)
    assert "state_dict" in payload and "encoder.w1" in payload["state_dict"]
    assert yaml.safe_load((exp / "seeds.yaml").read_text())["seeds"] == [0]
    meta = json.loads((exp / "run_meta.json").read_text())
    assert meta["seed_source"] == "seeds_file" and meta["full_protocol"] is True
    assert meta["smoke"] is True and meta["seeds"] == [0]
    assert meta["overrides"]["max_epochs"] is None and meta["overrides"]["cli_seeds"] is None
    assert diag["embedding_collapse_fraction"].between(0, 1).all()
    assert (diag["n_zero_prototypes"].between(0, 2)).all()
    assert {"embedding_collapse_fraction_train_total", "n_zero_prototypes_train_total"} <= set(diag)


def test_two_runs_identical(synthetic):
    a = run_exp(synthetic, "a")
    b = run_exp(synthetic, "b")
    for name in ["gazeproto/predictions.csv", "gazeproto/thresholds.csv",
                 "proto_diagnostics.csv", "epoch_trace.csv"]:
        pd.testing.assert_frame_equal(
            pd.read_csv(a / name).drop(columns=["seconds"], errors="ignore"),
            pd.read_csv(b / name).drop(columns=["seconds"], errors="ignore"))


def test_restricted_run_writes_no_summary(synthetic):
    exp = gp_run.run_experiment(synthetic["config_path"], exp_name="dev", cli_seeds=[0],
                                outer_folds=[0], max_epochs=3)
    assert (exp / "gazeproto/predictions.csv").exists()
    assert not (exp / "summary_all.csv").exists()
    assert not (exp / "mmse_contrasts.csv").exists()
    assert pd.read_csv(exp / "proto_diagnostics.csv")["outer"].eq(0).all()
    meta = json.loads((exp / "run_meta.json").read_text())
    assert meta["seed_source"] == "cli" and meta["full_protocol"] is False
    assert meta["overrides"] == {
        "config": str(synthetic["config_path"]), "exp_name": "dev", "cli_seeds": [0],
        "outer_folds": [0], "max_epochs": 3, "output_root": None}


def test_cli_seeds_run_is_not_full_protocol(synthetic):
    """Even with all folds, seeds that do not come from seeds_file are not 'full'."""
    exp = gp_run.run_experiment(synthetic["config_path"], exp_name="cli", cli_seeds=[0])
    assert not (exp / "summary_all.csv").exists()
    assert json.loads((exp / "run_meta.json").read_text())["full_protocol"] is False


def test_existing_experiment_dir_is_refused(synthetic):
    run_exp(synthetic, "dup")
    with pytest.raises(FileExistsError):
        run_exp(synthetic, "dup")


def test_single_scoring_outputs(synthetic):
    exp = run_exp(synthetic, "two")
    meta = json.loads((exp / "run_meta.json").read_text())
    assert "primary_scoring" not in meta
    assert sorted(p.name for p in exp.iterdir() if p.is_dir()) == ["gazeproto", "models"]
    for name in ["predictions.csv", "thresholds.csv", "best_params.csv", "metrics_per_seed.csv",
                 "summary.csv", "selection/oof.csv"]:
        assert (exp / "gazeproto" / name).exists(), name
    summary = pd.read_csv(exp / "summary_all.csv")
    assert summary["model"].drop_duplicates().tolist() == ["gazeproto"]
    pd.testing.assert_frame_equal(summary, pd.read_csv(exp / "gazeproto" / "summary.csv"))
    contrasts = pd.read_csv(exp / "mmse_contrasts.csv")
    assert contrasts["head"].tolist() == ["gazeproto"] * 2
    assert len(list((exp / "models" / "seed_0").glob("outer_*/*.pt"))) == 4 * 4


def test_outer_test_perturbation_probe_ensemble(synthetic):
    """Flipping outer-test labels changes no probability in the ensemble (labels are read at
    scoring only); the thresholds stay identical too."""
    import copy
    from baseline import data as bdata
    from GazeProto import evaluation, train
    cfg = gp_run.load_config(synthetic["config_path"])
    pcfg = copy.deepcopy(cfg["gazeproto"])
    pcfg["training"].update(max_epochs=3, min_epochs=2, patience=2)
    pcfg["episode"].update(k_support=3, q_query=3, q_min=2, k_min=2, episodes_per_epoch=2)
    cohort = bdata.load_cohort(cfg)
    folds = bdata.load_folds(cfg, cohort.session_ids, cohort.subject_ids)
    tr, te = folds.outer[0]
    y = np.asarray(cohort.y)
    y2 = y.copy()
    y2[te] = 1 - y2[te]
    out = []
    for labels in (y, y2):
        r = train.run_outer_fold(cohort.X, labels, cohort.subject_ids, tr, te, folds.inner[0],
                                 pcfg, 0, 0)
        out.append(evaluation.result_rows(r, labels, cohort.session_ids, cohort.subject_ids,
                                          cfg["threshold"]))
    p0, p1 = out[0]["predictions"], out[1]["predictions"]
    assert [r["prob"] for r in p0] == [r["prob"] for r in p1]
    assert [r["threshold"] for r in p0] == [r["threshold"] for r in p1]
    assert [r["y_true"] for r in p0] != [r["y_true"] for r in p1]


def test_run_saves_plain_linear_state(synthetic):
    exp = gp_run.run_experiment(synthetic["config_path"], exp_name="arch", smoke=True,
                                cli_seeds=[0], outer_folds=[0])
    state = torch.load(next((exp / "models").rglob("inner_0.pt")), weights_only=False)["state_dict"]
    assert "encoder.w2" not in state and state["direct.weight"].shape == (2, 125)
