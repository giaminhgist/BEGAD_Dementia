"""Tests for the 125-column CN/MCI/AD feature extraction with hand-computed synthetic events."""
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import features as F  # noqa: E402

NAN = float("nan")
SPEC = F.load_spec()
TASKS = ["KD_demo", "KD_1", "KD_2", "KD_3", "lukeminen_harj", "lukeminen_1"]

TASK_FAMILIES = [
    "dir_entropy", "fix_count", "fixation_nn_mean_distance",
    "fixation_transition_amplitude_median_px", "fix_dur_cv", "gaze_dispersion_cv",
    "kd_quadrant_transition_count", "large_saccade_proportion", "regression_prop",
    "revisit_prop", "saccade_amplitude_median", "scanpath_acceleration",
    "scanpath_recurrence_rate", "task_duration_s", "gaze_path_length", "kd_row_dwell_cv",
    "sacc_amp_mean", "saccade_count", "scanpath_entropy_rate", "scanpath_norm",
]
COMMON_FEATURES = [
    "total_duration_s", "total_fixation_count", "fix_amp_coupling", "pupil_median_mm",
    "kd_card_movement_similarity",
]
DERIVED = {"total_duration_s": "task_duration_s", "total_fixation_count": "fix_count"}

KD1_DIAG = math.hypot(746.0, 566.0)
KD2_DIAG = math.hypot(744.0, 525.0)


def ev(task, etype, start, end, x=NAN, y=NAN, **kw):
    row = {c: NAN for c in F.EVENT_COLUMNS}
    row.update(trial_id=task, event_type=etype, start_ms=start, end_ms=end,
               duration_ms=end - start, fix_x_mcs=x, fix_y_mcs=y,
               start_validity_left=0, end_validity_left=0,
               start_validity_right=0, end_validity_right=0)
    row.update(kw)
    return row


def table(rows):
    return pd.DataFrame(rows, columns=F.EVENT_COLUMNS)


def fixseq(task, pts, dur=100, step=1000, start0=0, **kw):
    return [ev(task, "Fixation", start0 + i * step, start0 + i * step + dur, x, y, **kw)
            for i, (x, y) in enumerate(pts)]


def feats(rows):
    return F.compute_session_features(table(rows), SPEC)


def approx(v):
    return pytest.approx(v, rel=1e-9, abs=1e-12)


# ---------------------------------------------------------------- structure
def test_spec_counts_and_column_order():
    names = F.feature_names(SPEC)
    assert SPEC["n_columns_total"] == 125
    assert SPEC["n_task_families"] == 20
    assert SPEC["n_common_features"] == 5
    assert len(names) == 125 and len(set(names)) == 125
    assert [f["name"] for f in SPEC["task_families"]] == TASK_FAMILIES
    assert [f["name"] for f in SPEC["common_features"]] == COMMON_FEATURES
    assert names[0] == "dir_entropy__KD_demo"
    assert names[:6] == [f"dir_entropy__{t}" for t in TASKS]
    assert names[114] == "scanpath_norm__KD_demo"
    assert names[114:120] == [f"scanpath_norm__{t}" for t in TASKS]
    assert names[-5:] == COMMON_FEATURES
    out = feats([ev("KD_1", "Fixation", 0, 100, 10, 10)])
    assert list(out) == names


def test_every_feature_has_an_implementation():
    F.assert_registry_complete(SPEC)
    assert set(F.TASK_FUNCS) == set(TASK_FAMILIES)
    assert set(F.COMMON_FUNCS) == set(COMMON_FEATURES) - set(DERIVED)
    assert F.DERIVED_COMMON == DERIVED


def test_feature_dictionary_one_row_per_column():
    d = F.feature_dictionary(SPEC)
    assert len(d) == 125
    assert list(d.columns) == [
        "name", "family", "scope", "task", "formula", "unit", "required_inputs",
        "min_events", "missing_value_handling",
    ]
    assert d["name"].tolist() == F.feature_names(SPEC)
    assert set(d.loc[d["task"] == "", "name"]) == set(COMMON_FEATURES)
    assert d["formula"].str.len().gt(0).all()


# ---------------------------------------------------------------- timing / counts
def test_task_duration_and_counts():
    rows = [ev("KD_1", "Saccade", 100, 150), ev("KD_1", "Fixation", 0, 100, 100, 62)]
    o = feats(rows)
    assert o["task_duration_s__KD_1"] == approx(0.15)
    assert o["fix_count__KD_1"] == 1
    assert o["saccade_count__KD_1"] == 1
    assert math.isnan(o["task_duration_s__KD_2"])
    assert math.isnan(o["fix_count__KD_2"])
    assert math.isnan(o["saccade_count__KD_2"])


def test_zero_fixations_with_saccades_gives_zero_count():
    o = feats([ev("KD_1", "Saccade", 0, 20, amplitude_deg=1.0)])
    assert o["fix_count__KD_1"] == 0
    assert o["saccade_count__KD_1"] == 1
    assert math.isnan(o["fix_dur_cv__KD_1"])


# ---------------------------------------------------------------- fixation duration
def test_fix_dur_cv_hand_computed():
    d = [100, 120, 140, 160, 180, 200, 220, 240, 260, 500]
    rows = []
    t = 0
    for di in d:
        rows.append(ev("KD_1", "Fixation", t, t + di, 100, 62))
        t += di + 50
    o = feats(rows)
    assert o["fix_count__KD_1"] == 10
    assert o["fix_dur_cv__KD_1"] == approx(statistics.stdev(d) / np.mean(d))
    assert o["task_duration_s__KD_1"] == approx((t - 50) / 1000)
    assert math.isnan(o["fix_dur_cv__KD_2"])


def test_fix_dur_cv_drops_nan_durations():
    rows = fixseq("KD_1", [(100, 62)] * 10)
    rows[4]["duration_ms"] = NAN
    assert math.isnan(feats(rows)["fix_dur_cv__KD_1"])
    rows = fixseq("KD_1", [(100, 62)] * 11)
    rows[4]["duration_ms"] = NAN
    assert not math.isnan(feats(rows)["fix_dur_cv__KD_1"])


# ---------------------------------------------------------------- saccades
def test_sacc_amp_mean_hand_computed():
    rows = [ev("KD_1", "Saccade", i * 100, i * 100 + 20, amplitude_deg=0.5 + i)
            for i in range(10)]
    o = feats(rows)
    assert o["sacc_amp_mean__KD_1"] == approx(5.0)
    rows[3]["amplitude_deg"] = NAN
    assert math.isnan(feats(rows)["sacc_amp_mean__KD_1"])
    rows = [ev("KD_1", "Saccade", i * 100, i * 100 + 20, amplitude_deg=NAN)
            for i in range(9)]
    assert math.isnan(feats(rows)["sacc_amp_mean__KD_1"])


def test_large_saccade_proportion_and_amplitude_median():
    amps = [0.5 + i for i in range(12)]
    rows = [ev("KD_1", "Fixation", i * 100, i * 100 + 50, 100, 62, saccadic_amplitude=a)
            for i, a in enumerate(amps)]
    o = feats(rows)
    assert o["large_saccade_proportion__KD_1"] == approx(2 / 12)   # 10.5 and 11.5
    assert o["saccade_amplitude_median__KD_1"] == approx(6.0)
    rows = [ev("KD_1", "Fixation", i * 100, i * 100 + 50, 100, 62, saccadic_amplitude=1.0 + i)
            for i in range(10)]
    assert feats(rows)["saccade_amplitude_median__KD_1"] == approx(5.5)
    assert math.isnan(feats(rows[:9])["saccade_amplitude_median__KD_1"])
    assert math.isnan(feats(rows[:9])["large_saccade_proportion__KD_1"])


# ---------------------------------------------------------------- line structure
KD1_PTS = [(100, 62.5), (200, 62.5), (300, 62.5), (250, 62.5), (260, 62.5), (500, 80),
           (60, 130.5), (160, 130.5), (160, 62.5), (300, 62.5), (40, 62.5)]


def test_regression_prop_hand_computed():
    # 10 transitions: prog, prog, regression, refixation, prog, return sweep, prog, ILR,
    # prog, regression. Regression share = 2 / (10 - 1 return sweep).
    o = feats(fixseq("KD_1", KD1_PTS))
    assert o["regression_prop__KD_1"] == approx(2 / 9)


def test_regression_prop_minimum_nine_transitions():
    o = feats(fixseq("KD_1", [(100 + 10 * i, 62.5) for i in range(9)]))
    assert math.isnan(o["regression_prop__KD_1"])
    o = feats(fixseq("KD_1", [(100 + 10 * i, 62.5) for i in range(10)]))
    assert o["regression_prop__KD_1"] == approx(0.0)


KD2_PTS = [(50, 20), (200, 20), (350, 20), (600, 20), (60, 82), (40, 82), (400, 82),
           (650, 82), (45, 144), (150, 144), (300, 144), (620, 144)]


def test_scanpath_norm_hand_computed():
    dists = [150, 150, 250, math.hypot(540, 62), 20, 360, 250, math.hypot(605, 62),
             105, 150, 320]
    o = feats(fixseq("KD_2", KD2_PTS, dur=100))
    assert o["scanpath_norm__KD_2"] == approx(sum(dists) / 656)
    assert math.isnan(feats(fixseq("KD_2", KD2_PTS[:9]))["scanpath_norm__KD_2"])


def test_dir_entropy_hand_computed():
    # sectors: 0 x 8 (progressive), 3 x 2 (return sweeps ~173-174 deg), 4 x 1 (exactly 180 deg)
    p = np.array([8, 2, 1]) / 11
    expected = -(p * np.log2(p)).sum() / 3
    o = feats(fixseq("KD_2", KD2_PTS, dur=100))
    assert o["dir_entropy__KD_2"] == approx(expected)
    assert math.isnan(feats(fixseq("KD_2", KD2_PTS[:9]))["dir_entropy__KD_2"])


def test_fixation_nn_mean_distance():
    pts = [(i * 100, 100) for i in range(10)]
    o = feats(fixseq("KD_1", pts))
    assert o["fixation_nn_mean_distance__KD_1"] == approx(100.0)
    assert math.isnan(feats(fixseq("KD_1", pts[:9]))["fixation_nn_mean_distance__KD_1"])


def test_fixation_transition_amplitude_median():
    pts = [(i * 10, 100) for i in range(10)]
    o = feats(fixseq("KD_1", pts))
    assert o["fixation_transition_amplitude_median_px__KD_1"] == approx(10.0)
    assert math.isnan(
        feats(fixseq("KD_1", pts[:9]))["fixation_transition_amplitude_median_px__KD_1"])


def test_transition_minimum_nine():
    o = feats(fixseq("KD_1", [(100 + 10 * i, 62.5) for i in range(9)]))
    assert math.isnan(o["scanpath_norm__KD_1"])
    o = feats(fixseq("KD_1", [(100 + 10 * i, 62.5) for i in range(10)]))
    assert o["scanpath_norm__KD_1"] == approx(90 / 673)


# ---------------------------------------------------------------- dispersion / quadrants
def test_gaze_dispersion_cv_hand_computed():
    w1 = [(0, 62.5), (10, 62.5)] * 5          # centroid 5, RMS 5
    w2 = [(0, 62.5), (20, 62.5)] * 5          # centroid 10, RMS 10
    vals = [5 / KD1_DIAG, 10 / KD1_DIAG]
    expected = statistics.stdev(vals) / np.mean(vals)
    o = feats(fixseq("KD_1", w1 + w2))
    assert o["gaze_dispersion_cv__KD_1"] == approx(expected)
    # An incomplete third window is dropped, so 9 extra fixations change nothing.
    o2 = feats(fixseq("KD_1", w1 + w2 + [(100, 62.5)] * 9))
    assert o2["gaze_dispersion_cv__KD_1"] == approx(expected)
    assert math.isnan(feats(fixseq("KD_1", w1 + w2[:9]))["gaze_dispersion_cv__KD_1"])


def test_kd_quadrant_transition_count():
    pts = [(100, 62.5)] * 5 + [(500, 62.5)] * 5   # 9 transitions, one quadrant change
    o = feats(fixseq("KD_1", pts))
    assert o["kd_quadrant_transition_count__KD_1"] == approx(1.0)
    assert math.isnan(
        feats(fixseq("KD_1", pts[:9]))["kd_quadrant_transition_count__KD_1"])


def test_revisit_prop_hand_computed():
    # KD_1: text_left 29, W 673 -> column width 84.125.
    seq = [(40, 62.5), (60, 62.5), (150, 62.5), (50, 62.5), (240, 62.5), (250, 62.5),
           (150, 62.5), (40, 130.5), (45, 130.5), (40, 62.5), (600, 62.5), (610, 62.5)]
    o = feats(fixseq("KD_1", seq))
    # visits: A B A C B D A E = 8; revisits: 3rd (A), 5th (B), 7th (A)
    assert o["revisit_prop__KD_1"] == approx(3 / 8)
    assert math.isnan(feats(fixseq("KD_1", seq[:9]))["revisit_prop__KD_1"])
    o = feats(fixseq("KD_1", [(40, 62.5)] * 10))
    assert o["revisit_prop__KD_1"] == approx(0.0)


# ---------------------------------------------------------------- scanpath dynamics
def test_scanpath_acceleration_hand_computed():
    starts = [0, 100, 300, 400, 600, 700, 900, 1000, 1200, 1300, 1500]
    rows = [ev("KD_1", "Fixation", s, s, i * 100, 62.5) for i, s in enumerate(starts)]
    # gaps alternate 100/200 ms, distances are 100 px, speeds alternate 1000/500 px/s.
    # Consecutive speed samples differ by 500 px/s over dt alternating 0.2/0.1 s:
    # 5 pairs with dt 0.2 and 4 pairs with dt 0.1.
    expected = (5 * 500 / 0.2 + 4 * 500 / 0.1) / 9 / KD1_DIAG
    o = feats(rows)
    assert o["scanpath_acceleration__KD_1"] == approx(expected)
    assert math.isnan(feats(rows[:9])["scanpath_acceleration__KD_1"])


def saccade_rows(task="KD_1", n=10, amp=2.0, d=50.0):
    return [ev(task, "Saccade", 100000 + i * 100, 100000 + i * 100 + 20,
               amplitude_deg=amp,
               start_gaze_point_x_adcs_px=0.0, end_gaze_point_x_adcs_px=d,
               start_gaze_point_y_adcs_px=0.0, end_gaze_point_y_adcs_px=0.0)
            for i in range(n)]


def test_scanpath_recurrence_rate_hand_computed():
    pts = [(0, 0), (100, 0), (200, 0), (300, 0), (400, 0), (500, 0), (600, 0), (700, 0),
           (800, 0), (10, 0)]
    o = feats(saccade_rows() + fixseq("KD_1", pts))
    # px_per_deg = 50 / 2 = 25. Only the last fixation (x = 10) returns within 25 px.
    assert o["scanpath_recurrence_rate__KD_1"] == approx(1 / 8)
    assert math.isnan(feats(saccade_rows() + fixseq("KD_1", pts[:9]))[
        "scanpath_recurrence_rate__KD_1"])
    assert math.isnan(feats(fixseq("KD_1", pts))["scanpath_recurrence_rate__KD_1"])


def test_scanpath_entropy_rate_hand_computed():
    # Transition sectors: 0,1,0,2,0,3,0,4,0,5 -> current sectors 0 x5, others x1.
    steps = [(10, 0), (10, 10), (10, 0), (0, 10), (10, 0), (-10, 10), (10, 0),
             (-10, 0), (10, 0), (-10, -10)]
    x = y = 500.0
    pts = [(x, y)]
    for dx, dy in steps:
        x, y = x + dx, y + dy
        pts.append((x, y))
    expected = (5 / 9) * math.log2(5) / 3
    o = feats(fixseq("KD_1", pts))
    assert o["scanpath_entropy_rate__KD_1"] == approx(expected)
    assert math.isnan(feats(fixseq("KD_1", pts[:10]))["scanpath_entropy_rate__KD_1"])


def test_scanpath_entropy_rate_broken_by_missing_coordinate():
    steps = [(10, 0), (10, 10), (10, 0), (0, 10), (10, 0), (-10, 10), (10, 0),
             (-10, 0), (10, 0), (-10, -10)]
    x = y = 500.0
    pts = [(x, y)]
    for dx, dy in steps:
        x, y = x + dx, y + dy
        pts.append((x, y))
    pts[5] = (NAN, NAN)
    assert math.isnan(feats(fixseq("KD_1", pts))["scanpath_entropy_rate__KD_1"])


def test_kd_row_dwell_cv_hand_computed():
    rows = []
    for line, (yy, dur) in enumerate([(62.5, 100), (130.5, 200), (196.5, 300)]):
        for k in range(4):
            rows.append(ev("KD_1", "Fixation", line * 10000 + k * 1000,
                           line * 10000 + k * 1000 + dur, 100 + 100 * k, yy))
    # Row dwell: 400, 800, 1200 -> mean 800, sample sd 400.
    o = feats(rows)
    assert o["kd_row_dwell_cv__KD_1"] == approx(0.5)
    assert math.isnan(feats(rows[:9])["kd_row_dwell_cv__KD_1"])    # 9 duration-valid fixations
    two_rows = rows[:4] + rows[4:9]                                # 9 fixations again
    assert math.isnan(feats(two_rows)["kd_row_dwell_cv__KD_1"])


# ---------------------------------------------------------------- gaze path
def test_gaze_path_length_hand_computed():
    rows = []
    for i in range(9):
        rows.append(ev("KD_1", "Fixation", i * 100, i * 100 + 100,
                       start_gaze_point_x_adcs_px=i * 10.0,
                       end_gaze_point_x_adcs_px=i * 10.0 + 5.0,
                       start_gaze_point_y_adcs_px=0.0, end_gaze_point_y_adcs_px=0.0))
    # Retained x sequence after collapsing equal timestamps: 0,5,15,...,85.
    o = feats(rows)
    assert o["gaze_path_length__KD_1"] == approx(85.0)
    assert math.isnan(feats(rows[:8])["gaze_path_length__KD_1"])


# ---------------------------------------------------------------- common
def test_fix_amp_coupling_hand_computed():
    from scipy.stats import spearmanr
    rows = []
    for task in ("KD_1", "KD_2"):
        for i in range(30):
            rows.append(ev(task, "Fixation", i * 300, i * 300 + (100 + (i * 37) % 90),
                           100, 62, saccadic_amplitude=1 + (i * 13) % 17))
    amp = [1 + (i * 13) % 17 for i in range(1, 30)] * 2
    dur = [100 + (i * 37) % 90 for i in range(1, 30)] * 2
    o = feats(rows)
    assert o["fix_amp_coupling"] == approx(spearmanr(amp, dur)[0])
    fewer = [r for r in rows if r["trial_id"] == "KD_1"][:25]
    assert math.isnan(feats(fewer)["fix_amp_coupling"])   # 24 pairs < 50


def test_pupil_median_mm_hand_computed():
    rows = [ev("KD_1", "Fixation", i * 1000, i * 1000 + 100, 100, 62,
               start_pupil_left=3.0 + 0.1 * i, end_pupil_left=3.0 + 0.1 * i,
               start_pupil_right=3.0 + 0.1 * i, end_pupil_right=3.0 + 0.1 * i)
            for i in range(10)]
    o = feats(rows)
    assert o["pupil_median_mm"] == approx(3.45)
    assert math.isnan(feats(rows[:9])["pupil_median_mm"])


def test_pupil_median_invalid_samples():
    rows = [ev("KD_1", "Fixation", i * 1000, i * 1000 + 100, 100, 62,
               start_pupil_left=99.0, end_pupil_left=3.0, start_validity_left=4,
               start_pupil_right=3.2, end_pupil_right=3.2)
            for i in range(10)]
    assert feats(rows)["pupil_median_mm"] == approx(3.1)
    rows = [ev("KD_1", "Fixation", i * 1000, i * 1000 + 100, 100, 62,
               start_pupil_left=0.0, end_pupil_left=-1.0,
               start_pupil_right=NAN, end_pupil_right=NAN) for i in range(10)]
    assert math.isnan(feats(rows)["pupil_median_mm"])


def test_total_duration_and_total_fixation_count():
    rows = []
    for j, t in enumerate(TASKS):
        rows += [ev(t, "Fixation", 0, 100), ev(t, "Fixation", 1000 * (j + 1), 1000 * (j + 1) + 100)]
    o = feats(rows)
    assert o["total_duration_s"] == approx(21.6)
    assert o["total_fixation_count"] == 12
    o = feats(rows[:-2])    # lukeminen_1 missing -> NaN, not a partial sum
    assert math.isnan(o["total_duration_s"])
    assert math.isnan(o["total_fixation_count"])


def kd_card_rows(task, xmax):
    return [ev(task, "Fixation", i * 100, i * 100 + 50, i * (xmax / 9), 50.0,
               start_media_width=100.0, start_media_height=100.0) for i in range(10)]


def test_kd_card_movement_similarity_hand_computed():
    rows = (kd_card_rows("KD_demo", 90) + kd_card_rows("KD_1", 90)
            + kd_card_rows("KD_2", 45) + kd_card_rows("KD_3", 45))
    # Same direction for every pair; length ratio 0.5 for the four long-short pairs and 1
    # for the two same-length pairs: (1 + 1 + 4 * 0.75) / 6.
    o = feats(rows)
    assert o["kd_card_movement_similarity"] == approx(5 / 6)
    rows = (kd_card_rows("KD_demo", 90) + kd_card_rows("KD_1", 90)
            + kd_card_rows("KD_2", 45) + kd_card_rows("KD_3", 45)[:9])
    assert math.isnan(feats(rows)["kd_card_movement_similarity"])


# ---------------------------------------------------------------- ordering / leakage / IO
def test_unsorted_input_and_non_task_rows_ignored():
    rows = fixseq("KD_2", KD2_PTS, dur=100)
    shuffled = rows[::-1] + [ev(NAN, "Fixation", 0, 100, 1, 1),
                             ev("none", "Fixation", 0, 100, 1, 1)]
    a = feats(rows)
    b = feats(shuffled)
    for k in a:
        assert (math.isnan(a[k]) and math.isnan(b[k])) or a[k] == b[k], k


def test_metadata_leak_guard():
    assert not set(F.EVENT_COLUMNS) & set(F.FORBIDDEN_COLUMNS)
    for c in ["group", "group_code", "age", "sex", "mmse", "cdr_global", "subject_id", "visit",
              "used_in_analysis"]:
        assert c in F.FORBIDDEN_COLUMNS
    df = table(fixseq("KD_1", [(100, 62)] * 12))
    df["group"] = "AD"
    with pytest.raises(ValueError):
        F.compute_session_features(df, SPEC)


def test_loader_never_reads_metadata_and_features_ignore_labels(tmp_path):
    rows = fixseq("KD_2", KD2_PTS)
    base = table(rows)
    for lab in ["CN", "AD"]:
        d = base.copy()
        d.insert(0, "group", lab)
        d.insert(0, "mmse", 12.0 if lab == "AD" else 30.0)
        d.insert(0, "session_id", "S1")
        d.to_csv(tmp_path / f"S1_{lab}.csv", index=False)
    a = F.read_events(tmp_path / "S1_CN.csv")
    b = F.read_events(tmp_path / "S1_AD.csv")
    assert list(a.columns) == F.EVENT_COLUMNS and not set(a.columns) & set(F.FORBIDDEN_COLUMNS)
    fa = F.compute_session_features(a, SPEC)
    fb = F.compute_session_features(b, SPEC)
    assert all((math.isnan(fa[k]) and math.isnan(fb[k])) or fa[k] == fb[k] for k in fa)


def test_build_table_rows_and_columns(tmp_path):
    fdir = tmp_path / "file"
    fdir.mkdir()
    meta = []
    for i, g in enumerate(["CN", "MCI", "AD"]):
        sid = f"S{i}"
        d = table(fixseq("KD_2", KD2_PTS))
        d.to_csv(fdir / f"{sid}.csv", index=False)
        meta.append({"session_id": sid, "subject_id": f"P{i}", "visit": "baseline", "group": g,
                     "group_code": i, "used_in_analysis": True, "age": 70})
    out = F.build_feature_table(pd.DataFrame(meta), fdir, SPEC)
    assert len(out) == 3
    assert list(out.columns) == F.META_COLUMNS + F.feature_names(SPEC)
    assert len(out.columns) == 6 + 125
    assert out["session_id"].tolist() == ["S0", "S1", "S2"]


def test_io_paths_resolve_against_project_root():
    paths = F.load_paths(SPEC)
    assert paths.participants == F.PROJECT_ROOT / "dataset/preprocessed_dataset/participants.csv"
    assert paths.file_dir == F.PROJECT_ROOT / "dataset/preprocessed_dataset/file"
    assert paths.output_dir == (F.PROJECT_ROOT / SPEC["io"]["output_dir"]).resolve()
    assert SPEC["io"]["output_dir"] == "dataset/dementia_features"
    assert paths.output_dir == F.PROJECT_ROOT / "dataset/dementia_features"
    assert paths.participants.is_absolute()
    assert paths.file_dir.is_absolute()
    assert paths.output_dir.is_absolute()


def test_io_path_overrides(tmp_path):
    p, f, o = tmp_path / "participants.csv", tmp_path / "file", tmp_path / "out"
    paths = F.load_paths(SPEC, out_override=o, participants_override=p, file_dir_override=f)
    assert (paths.participants, paths.file_dir, paths.output_dir) == (p, f, o)


def test_load_paths_requires_io_section():
    spec = {k: v for k, v in SPEC.items() if k != "io"}
    with pytest.raises(ValueError):
        F.load_paths(spec)


def test_write_feature_outputs_synthetic(tmp_path):
    fdir = tmp_path / "file"
    fdir.mkdir()
    meta = []
    for i, g in enumerate(["CN", "MCI", "AD"]):
        sid = f"S{i}"
        d = table(fixseq("KD_2", KD2_PTS))
        d.insert(0, "group", g)          # metadata in the gaze file must be ignored
        d.to_csv(fdir / f"{sid}.csv", index=False)
        meta.append({"session_id": sid, "subject_id": f"P{i}", "visit": "baseline", "group": g,
                     "group_code": i, "used_in_analysis": True, "age": 70})
    participants = tmp_path / "participants.csv"
    pd.DataFrame(meta).to_csv(participants, index=False)
    out_dir = tmp_path / "out"
    paths = F.load_paths(SPEC, out_override=out_dir, participants_override=participants,
                         file_dir_override=fdir)
    out = F.write_feature_outputs(paths, SPEC)
    assert len(out) == 3
    assert list(out.columns) == F.META_COLUMNS + F.feature_names(SPEC)
    table_csv = out_dir / "participant_features.csv"
    dict_csv = out_dir / "feature_dictionary.csv"
    assert table_csv.exists() and dict_csv.exists()
    df = pd.read_csv(table_csv)
    assert len(df) == 3 and len(df.columns) == 6 + 125
    assert list(df.columns) == F.META_COLUMNS + F.feature_names(SPEC)
    assert df["session_id"].tolist() == ["S0", "S1", "S2"]
    assert len(pd.read_csv(dict_csv)) == 125


def test_real_output_if_present():
    paths = F.load_paths(SPEC)
    p = paths.output_dir / "participant_features.csv"
    if not p.exists():
        pytest.skip("pipeline not yet run")
    df = pd.read_csv(p)
    assert len(df) == 203
    assert list(df.columns) == F.META_COLUMNS + F.feature_names(SPEC)
    assert (df["session_id"].notna() & df["subject_id"].notna()
            & df["visit"].notna() & df["group"].notna()
            & df["group_code"].notna() & df["used_in_analysis"].notna()).all()
    d = pd.read_csv(paths.output_dir / "feature_dictionary.csv")
    assert len(d) == 125
