"""Tests for the shared seed-file loader and the CLI override."""
from __future__ import annotations

import pandas as pd
import pytest
import yaml

from baseline.data import DEFAULT_CONFIG, load_config, load_seeds
from baseline.run import resolve_seeds
from baseline import run as run_mod

EXPECTED_SEEDS = [
    0, 1, 7, 13, 21, 42, 123, 1234, 2024, 3407,
    2, 3, 5, 11, 17, 29, 71, 101, 777, 999,
    4, 6, 8, 9, 10, 12, 23, 37, 314, 2025,
]


def _cfg_with(tmp_path, content: str) -> dict:
    path = tmp_path / "seeds.yaml"
    path.write_text(content, encoding="utf-8")
    return {"seeds_file": path}


def test_shared_seed_file_has_30_unique_seeds():
    cfg = load_config()
    seeds = load_seeds(cfg)
    assert seeds == EXPECTED_SEEDS
    assert len(seeds) == 30
    assert len(set(seeds)) == 30
    assert all(type(seed) is int for seed in seeds)  # no bools/floats
    assert cfg["seeds_file"].name == "seeds.yaml"
    assert cfg["seeds_file"].parent.name == "config"


def test_seed_count_and_ids_change_with_one_list_edit(tmp_path):
    cfg = _cfg_with(tmp_path, "seeds: [3, 1, 2]\n")
    assert load_seeds(cfg) == [3, 1, 2]
    cfg = _cfg_with(tmp_path, "seeds: [9]\n")
    assert load_seeds(cfg) == [9]


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("seeds: []\n", "non-empty"),
        ("seeds: [1, 1]\n", "unique"),
        ("seeds: [1, 2, 2]\n", "unique"),
        ("seeds: [1, 'two']\n", "integer"),
        ("seeds: [1.5]\n", "integer"),
        ("seeds: [true]\n", "integer"),
        ("seeds: 7\n", "non-empty"),
        ("other: [1, 2]\n", "top-level"),
        ("", "top-level"),
    ],
)
def test_invalid_seed_files_rejected(tmp_path, content, match):
    with pytest.raises(ValueError, match=match):
        load_seeds(_cfg_with(tmp_path, content))


def test_cli_override_bypasses_the_seed_file(tmp_path):
    cfg = load_config()
    assert resolve_seeds(cfg, [5, 6]) == [5, 6]
    assert resolve_seeds({**cfg, "seeds_file": tmp_path / "absent.yaml"}, [7]) == [7]


def test_cli_override_end_to_end(tmp_path):
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw["output_root"] = str(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    run_mod.main(["--config", str(config), "--smoke", "--models", "lr",
                  "--seeds", "7", "--exp-name", "override"])

    exp = tmp_path / "override"
    predictions = pd.read_csv(exp / "lr" / "predictions.csv")
    assert set(predictions["seed"]) == {7}
    assert len(predictions) == 1 * 203 * 2  # 1 seed x 203 sessions x 2 variants
    assert yaml.safe_load((exp / "seeds.yaml").read_text(encoding="utf-8")) == {"seeds": [7]}


@pytest.mark.parametrize(
    ("seeds", "match"),
    [([], "non-empty"), ([0, 0, 1], "unique"), ([1.5], "integer"),
     (["a"], "integer"), ([True], "integer")],
)
def test_cli_seeds_are_validated(seeds, match):
    with pytest.raises(ValueError, match=match):
        resolve_seeds({"seeds_file": "unused"}, seeds)


def test_cli_seeds_duplicate_rejected_before_any_output(tmp_path):
    config = _write_tmp_config(tmp_path)
    with pytest.raises(ValueError, match="unique"):
        run_mod.main(["--config", str(config), "--smoke", "--models", "lr",
                      "--seeds", "0", "0", "1", "--exp-name", "dup"])
    assert not (tmp_path / "out" / "dup").exists()


def _write_tmp_config(tmp_path, **overrides):
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw["output_root"] = str(tmp_path / "out")
    raw.update(overrides)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return config


def test_copied_config_is_self_contained_for_seeds(tmp_path, monkeypatch):
    _stub_result(monkeypatch)
    config = _write_tmp_config(tmp_path)
    exp = run_mod.run(run_mod.argparse.Namespace(
        config=config, smoke=False, models=["lr"], seeds=[5, 3, 9], exp_name="selfc"))
    copied = load_config(exp / "config.yaml")
    assert copied["seeds_file"] == exp / "seeds.yaml"
    assert load_seeds(copied) == [5, 3, 9]
    # the rest of the copied config is unchanged
    original = load_config(config)
    assert {k: v for k, v in copied.items() if k != "seeds_file"} == \
        {k: v for k, v in original.items() if k != "seeds_file"}


def _stub_result(monkeypatch):
    from types import SimpleNamespace
    called = []

    def fake_run_model(model, *args, **kwargs):
        called.append(model)
        args[5].mkdir(parents=True, exist_ok=True)  # out_dir
        return SimpleNamespace(predictions=None, best_params=None)

    monkeypatch.setattr(run_mod.cv, "run_model", fake_run_model)
    monkeypatch.setattr(
        run_mod, "compute_summary",
        lambda *a, **k: pd.DataFrame(columns=run_mod.SUMMARY_COLUMNS))
    return called


def test_enabled_false_model_is_skipped_and_reenabling_runs_it(tmp_path, monkeypatch):
    called = _stub_result(monkeypatch)
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    for name, block in raw["models"].items():
        block["enabled"] = name in ("lr", "knn")
    raw["models"]["knn"]["enabled"] = False
    config = _write_tmp_config(tmp_path, models=raw["models"])
    run_mod.run(run_mod.argparse.Namespace(
        config=config, smoke=True, models=None, seeds=[1], exp_name="off"))
    assert called == ["lr"]

    called.clear()
    raw["models"]["knn"]["enabled"] = True
    config = _write_tmp_config(tmp_path, models=raw["models"])
    run_mod.run(run_mod.argparse.Namespace(
        config=config, smoke=True, models=None, seeds=[1], exp_name="on"))
    assert called == ["lr", "knn"]


@pytest.mark.parametrize("name", ["a#b", "a\\b", "a/b", "", "a b", "..x/y"])
def test_bad_exp_name_rejected_before_any_directory(tmp_path, name):
    config = _write_tmp_config(tmp_path)
    with pytest.raises(ValueError, match="exp_name|experiment name"):
        run_mod.run(run_mod.argparse.Namespace(
            config=config, smoke=False, models=["lr"], seeds=[1], exp_name=name))
    assert not (tmp_path / "out").exists()


def test_default_and_typical_experiment_names_pass():
    from datetime import datetime
    assert run_mod.experiment_name(None, datetime(2026, 1, 2)) == "experiment_02_01_2026"
    for name in ["smoke-1", "run_2.v3", "A"]:
        assert run_mod.experiment_name(name) == name


def test_config_copy_roundtrips_special_characters_in_path(tmp_path):
    config = _write_tmp_config(tmp_path)
    weird = tmp_path / "we ird #dir\\1 'q' \"d\" : x"
    weird.mkdir()
    dest = weird / "config.yaml"
    run_mod._write_config_copy(config, weird / "seeds.yaml", dest)
    copied = load_config(dest)
    assert copied["seeds_file"] == weird.resolve() / "seeds.yaml"


def test_validate_seeds_accepts_numpy_integers_as_plain_int():
    import numpy as np
    from baseline.data import validate_seeds
    out = validate_seeds([np.int64(3), np.uint32(4), 5], "t")
    assert out == [3, 4, 5]
    assert all(type(s) is int for s in out)


@pytest.mark.parametrize("seeds", [[True], [-1], [2**32], [1, 2**40]])
def test_validate_seeds_rejects_bool_and_out_of_range(seeds):
    from baseline.data import validate_seeds
    with pytest.raises(ValueError, match="integer|range"):
        validate_seeds(seeds, "t")


def test_validate_seeds_rejects_numpy_bool_and_accepts_bounds():
    import numpy as np
    from baseline.data import validate_seeds
    with pytest.raises(ValueError, match="integer"):
        validate_seeds([np.bool_(True)], "t")
    assert validate_seeds([0, 2**32 - 1], "t") == [0, 2**32 - 1]
    with pytest.raises(ValueError, match=r"\[0, 4294967295\]"):
        validate_seeds([-1], "t")
