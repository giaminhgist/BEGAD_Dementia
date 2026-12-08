"""Standalone gaze feature extraction for the CN/MCI/AD cohort.

This module implements ``features.yaml`` literally: one output row per session, with task features
named ``<family>__<trial_id>`` followed by the common features, in YAML order. The catalogue has
20 task families emitted for all six tasks and 5 common features, giving 125 columns.

Only the 23 event columns are ever loaded from a gaze file. Diagnosis, group, clinical scores and
all other session metadata stay outside the feature code; ``compute_session_features`` rejects any
non-event column passed to it.

Missing values are written as NaN. A feature returns NaN when its minimum-event requirement is not
met, when its required input is missing for all eligible events, or when the task has no events.
There is no imputation, no zero filling and no carrying values across tasks.

All filesystem paths come from the ``io`` section of ``features.yaml`` (with optional CLI
overrides) and are resolved against the project root.
"""
from __future__ import annotations

import argparse
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
SPEC_PATH = HERE / "features.yaml"

META_COLUMNS = ["session_id", "subject_id", "visit", "group", "group_code", "used_in_analysis"]

EVENT_COLUMNS = [
    "trial_id", "event_type", "start_ms", "end_ms", "duration_ms", "fix_x_mcs", "fix_y_mcs",
    "amplitude_deg", "saccadic_amplitude",
    "start_pupil_left", "end_pupil_left", "start_pupil_right", "end_pupil_right",
    "start_validity_left", "end_validity_left", "start_validity_right", "end_validity_right",
    "start_media_width", "start_media_height",
    "start_gaze_point_x_adcs_px", "start_gaze_point_y_adcs_px",
    "end_gaze_point_x_adcs_px", "end_gaze_point_y_adcs_px",
]

# Identity, diagnosis and clinical-state columns: never read by the feature code.
FORBIDDEN_COLUMNS = [
    "session_id", "subject_id", "visit", "group", "group_code", "group_source", "age", "sex",
    "sex_label", "used_in_analysis", "mmse", "mmse_flag", "verbal_fluency", "naming",
    "clock_drawing", "cdr_global", "cdr_memory", "cdr_orientation", "cdr_judgment",
    "cdr_community", "cdr_home_hobbies", "cdr_personal_care", "cdr_sob", "cog_original_tag",
    "wordlist_total", "copy_total",
]

NAN = float("nan")
FIX, SAC = "Fixation", "Saccade"
PROG, REG, REFIX, ILR, RS = 0, 1, 2, 3, 4


# ------------------------------------------------------------------ spec and paths
def load_spec(path: Path = SPEC_PATH) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


@dataclass(frozen=True)
class Paths:
    """Resolved filesystem locations used by the pipeline."""

    participants: Path
    file_dir: Path
    output_dir: Path


def _resolve_path(value) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def load_paths(spec: dict, out_override=None, participants_override=None,
               file_dir_override=None) -> Paths:
    """Resolve the ``io`` section of ``spec`` against the project root.

    CLI overrides take precedence and may be absolute or project-relative.
    """
    io = spec.get("io")
    if not isinstance(io, dict):
        raise ValueError("spec has no 'io' section")
    return Paths(
        participants=_resolve_path(
            io["participants"] if participants_override is None else participants_override),
        file_dir=_resolve_path(io["file_dir"] if file_dir_override is None else file_dir_override),
        output_dir=_resolve_path(io["output_dir"] if out_override is None else out_override),
    )


def feature_defs(spec: dict) -> list[dict]:
    """One dict per output column in YAML order (task families x tasks, then common)."""
    tasks = spec["globals"]["input"]["tasks"]
    defs = []
    for fam in spec["task_families"]:
        for task in fam.get("tasks", tasks):
            defs.append({**fam, "column": f"{fam['name']}__{task}", "task": task, "base": fam["name"]})
    for common in spec["common_features"]:
        defs.append({**common, "column": common["name"], "task": "", "base": common["name"]})
    return defs


def feature_names(spec: dict) -> list[str]:
    return [d["column"] for d in feature_defs(spec)]


# ------------------------------------------------------------------ small helpers
def _f(x) -> float:
    return NAN if x is None else float(x)


def _sd_over_mean(a) -> float:
    a = np.asarray(a, float)
    m = a.mean()
    return float(a.std(ddof=1) / m) if m != 0 else NAN


def _spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return NAN
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(spearmanr(x, y)[0])


# ------------------------------------------------------------------ pupil
def _eye_value(df: pd.DataFrame, side: str) -> np.ndarray:
    vals = []
    for pre in ("start", "end"):
        p = df[f"{pre}_pupil_{side}"].to_numpy(float)
        v = df[f"{pre}_validity_{side}"].to_numpy(float)
        good = (p > 0) & (v <= 1)          # NaN comparisons are False
        vals.append(np.where(good, p, np.nan))
    stack = np.vstack(vals)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(stack, axis=0)


def add_pupil_columns(ev: pd.DataFrame) -> pd.DataFrame:
    ev = ev.copy()
    pl, pr = _eye_value(ev, "left"), _eye_value(ev, "right")
    ev["pupil_L"], ev["pupil_R"] = pl, pr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ev["event_pupil"] = np.nanmean(np.vstack([pl, pr]), axis=0)
    return ev


def session_pupil_median(fix: pd.DataFrame) -> float:
    p = fix["event_pupil"].dropna().to_numpy(float) if "event_pupil" in fix else np.array([])
    return float(np.median(p)) if len(p) else NAN


# ------------------------------------------------------------------ transitions
def _transitions(fx, fy, geo, params):
    """Return dx, dy, dist and class codes for consecutive fixations (length n-1)."""
    dx, dy = np.diff(fx), np.diff(fy)
    dist = np.hypot(dx, dy)
    w_text = geo["text_right"] - geo["text_left"]
    cls = np.select(
        [
            (dx < -params["rs_dx_frac"] * w_text) & (dy > params["rs_dy_min_frac"] * geo["line_spacing"]),
            dy < params["ilr_dy_frac"] * geo["line_spacing"],
            dist < params["refix_dist_frac"] * geo["media_w"],
            dx < 0,
        ],
        [RS, ILR, REFIX, REG],
        default=PROG,
    )
    return dx, dy, dist, cls


def _grid_cells(fx, fy, geo):
    w_text = geo["text_right"] - geo["text_left"]
    line_y = np.asarray(geo["line_y"], float)
    line_idx = np.argmin(np.abs(fy[:, None] - line_y[None, :]), axis=1)
    col_idx = np.clip(np.floor((fx - geo["text_left"]) / w_text * 8), 0, 7).astype(int)
    return line_idx, col_idx


def _media_diag(geo) -> float:
    return math.hypot(geo["media_w"], geo["media_h"])


class TaskCtx:
    """Everything a task-level feature may use: this task's events only."""

    def __init__(self, ev: pd.DataFrame, task: str, spec: dict):
        g = spec["globals"]
        self.task, self.geo, self.params = task, g["stimulus_geometry"][task], g["transitions"]["params"]
        self.ev = ev
        self.n_events = len(ev)
        self.session_px_per_deg = NAN
        if self.n_events:
            self.t0 = float(ev["start_ms"].min())
            self.t1 = float(ev["end_ms"].max())
        else:
            self.t0 = self.t1 = NAN
        self.fix = ev[ev["event_type"] == FIX]
        self.sac = ev[ev["event_type"] == SAC]
        xy = self.fix[["fix_x_mcs", "fix_y_mcs"]].to_numpy(float)
        ok = ~np.isnan(xy).any(axis=1)
        self.fxy = self.fix[ok]
        self.fx, self.fy = xy[ok, 0], xy[ok, 1]
        self.fdur = self.fxy["duration_ms"].to_numpy(float)
        self.n_trans = max(len(self.fx) - 1, 0)
        if self.n_trans:
            self.dx, self.dy, self.dist, self.cls = _transitions(
                self.fx, self.fy, self.geo, self.params
            )
        else:
            self.dx = self.dy = self.dist = np.array([])
            self.cls = np.array([], dtype=int)

    @property
    def w_text(self) -> float:
        return self.geo["text_right"] - self.geo["text_left"]


TASK_FUNCS: dict = {}
COMMON_FUNCS: dict = {}


def task_feature(fn):
    TASK_FUNCS[fn.__name__] = fn
    return fn


def common_feature(fn):
    COMMON_FUNCS[fn.__name__] = fn
    return fn


# ------------------------------------------------------------------ timing and counts
@task_feature
def task_duration_s(c: TaskCtx):
    return (c.t1 - c.t0) / 1000 if c.n_events else NAN


@task_feature
def fix_count(c: TaskCtx):
    return float(len(c.fix)) if c.n_events else NAN


@task_feature
def saccade_count(c: TaskCtx):
    return float(len(c.sac)) if c.n_events else NAN


# ------------------------------------------------------------------ fixation durations
def _fdur(c: TaskCtx):
    return c.fix["duration_ms"].dropna().to_numpy(float)


@task_feature
def fix_dur_cv(c: TaskCtx):
    d = _fdur(c)
    return _sd_over_mean(d) if len(d) >= 10 else NAN


# ------------------------------------------------------------------ saccades
def _sacc_amp(c: TaskCtx):
    s = c.sac[c.sac["amplitude_deg"].notna()]
    return s["amplitude_deg"].to_numpy(float)


def _fix_amp_vals(c: TaskCtx):
    """saccadic_amplitude (incoming saccade) on Fixation rows, non-NaN."""
    return c.fix["saccadic_amplitude"].dropna().to_numpy(float)


@task_feature
def sacc_amp_mean(c: TaskCtx):
    a = _sacc_amp(c)
    return float(a.mean()) if len(a) >= 10 else NAN


@task_feature
def saccade_amplitude_median(c: TaskCtx):
    a = _fix_amp_vals(c)
    return float(np.median(a)) if len(a) >= 10 else NAN


@task_feature
def large_saccade_proportion(c: TaskCtx):
    a = _fix_amp_vals(c)
    return float((a > 10.0).sum() / len(a)) if len(a) >= 10 else NAN


# ------------------------------------------------------------------ line structure
@task_feature
def regression_prop(c: TaskCtx):
    if c.n_trans < 9:
        return NAN
    den = c.n_trans - int((c.cls == RS).sum())
    return float((c.cls == REG).sum() / den) if den > 0 else NAN


# ------------------------------------------------------------------ scanpath
@task_feature
def scanpath_norm(c: TaskCtx):
    return float(c.dist.sum() / c.w_text) if c.n_trans >= 9 else NAN


@task_feature
def fixation_transition_amplitude_median_px(c: TaskCtx):
    return float(np.median(c.dist)) if c.n_trans >= 9 else NAN


@task_feature
def dir_entropy(c: TaskCtx):
    if c.n_trans < 9:
        return NAN
    ang = np.degrees(np.arctan2(c.dy, c.dx)) % 360
    sector = np.floor(ang / 45).astype(int) % 8      # guards a float result of exactly 360.0
    _, counts = np.unique(sector, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum() / 3)


@task_feature
def revisit_prop(c: TaskCtx):
    # visit = maximal run of consecutive fixations in one grid cell; revisit = cell seen earlier.
    n = len(c.fx)
    if n < 10:
        return NAN
    line_idx, col_idx = _grid_cells(c.fx, c.fy, c.geo)
    cell = line_idx * 8 + col_idx
    visits = [cell[0]] + [cell[i] for i in range(1, n) if cell[i] != cell[i - 1]]
    seen, rev = set(), 0
    for v in visits:
        rev += v in seen
        seen.add(v)
    return float(rev / len(visits)) if visits else NAN


@task_feature
def fixation_nn_mean_distance(c: TaskCtx):
    n = len(c.fx)
    if n < 10:
        return NAN
    d = np.hypot(c.fx[:, None] - c.fx[None, :], c.fy[:, None] - c.fy[None, :])
    np.fill_diagonal(d, np.inf)
    return float(d.min(axis=1).mean())


@task_feature
def gaze_dispersion_cv(c: TaskCtx):
    n = len(c.fx)
    if n < 20:
        return NAN
    diag = _media_diag(c.geo)
    vals = []
    for w in range(n // 10):
        x = c.fx[w * 10:(w + 1) * 10]
        y = c.fy[w * 10:(w + 1) * 10]
        rms = math.sqrt(float(np.mean((x - x.mean()) ** 2 + (y - y.mean()) ** 2)))
        vals.append(rms / diag)
    return _sd_over_mean(vals)


@task_feature
def kd_quadrant_transition_count(c: TaskCtx):
    if c.n_trans < 9:
        return NAN
    qx = (c.fx >= c.geo["media_w"] / 2).astype(int)
    qy = (c.fy >= c.geo["media_h"] / 2).astype(int)
    q = qx * 2 + qy
    return float((np.diff(q) != 0).sum())


# ------------------------------------------------------------------ scanpath geometry
def _recurrence(c: TaskCtx, r):
    """Recurrent pairs (j, k) with 0-based j <= k-2 and dist <= r; returns list of (k, js)."""
    n = len(c.fx)
    pairs = []
    for k in range(2, n):
        j = np.arange(0, k - 1)
        d = np.hypot(c.fx[j] - c.fx[k], c.fy[j] - c.fy[k])
        if (d <= r).any():
            pairs.append((k, j[d <= r]))
    return pairs


@task_feature
def scanpath_recurrence_rate(c: TaskCtx):
    n = len(c.fx)
    r = c.session_px_per_deg
    if n < 10 or not np.isfinite(r):
        return NAN
    rec = sum(1 for _, js in _recurrence(c, r) if len(js) > 0)
    return float(rec / (n - 2))


@task_feature
def scanpath_acceleration(c: TaskCtx):
    st = c.fxy["start_ms"].to_numpy(float)
    dur = c.fxy["duration_ms"].to_numpy(float)
    if len(st) < 2:
        return NAN
    g = st[1:] - (st[:-1] + dur[:-1])
    ok = ~np.isnan(g) & (g >= 5.0)
    if int(ok.sum()) < 9:
        return NAN
    speed = (c.dist[ok] / _media_diag(c.geo)) / (g[ok] / 1000.0)
    t = st[1:][ok] / 1000.0
    if len(speed) < 2:
        return NAN
    dt = np.diff(t)
    good = dt > 0
    if int(good.sum()) < 8:
        return NAN
    acc = np.abs(np.diff(speed)[good]) / dt[good]
    return float(acc.mean())


@task_feature
def scanpath_entropy_rate(c: TaskCtx):
    # Original Fixation row adjacency: a fixation with missing coordinates breaks the chain, so
    # no transition pair is formed across it. Do not use c.dx/c.dy, which bridge such fixations.
    fx = c.fix["fix_x_mcs"].to_numpy(float)
    fy = c.fix["fix_y_mcs"].to_numpy(float)
    if fx.size < 3:
        return NAN
    dx = np.diff(fx)
    dy = np.diff(fy)
    dist = np.hypot(dx, dy)
    valid = np.isfinite(dx) & np.isfinite(dy) & np.isfinite(dist) & (dist > 0)
    sector = np.zeros(dx.size, dtype=int)
    sector[valid] = np.floor(
        (np.degrees(np.arctan2(dy[valid], dx[valid])) % 360.0) / 45.0).astype(int) % 8
    pairs = [(int(sector[k]), int(sector[k + 1])) for k in range(dx.size - 1)
             if valid[k] and valid[k + 1]]
    if len(pairs) < 9 or len(set(pairs)) < 5:
        return NAN
    cur = np.asarray([p[0] for p in pairs], int)
    nxt = np.asarray([p[1] for p in pairs], int)
    h = 0.0
    for cc in np.unique(cur):
        m = cur == cc
        p_c = m.sum() / len(pairs)
        _, counts = np.unique(nxt[m], return_counts=True)
        p_next = counts / m.sum()
        h -= p_c * float(np.sum(p_next * np.log2(p_next)))
    return float(h / 3.0)


# ------------------------------------------------------------------ gaze path (retained rows)
def _retained_rows(c: TaskCtx):
    """Rebuild the two-row-per-event retained sequence.

    The start sample and the end sample of every Fixation and Saccade event are interleaved and
    sorted by timestamp; equal timestamps are collapsed keeping the first row. Empty arrays are
    returned for a task with no events.
    """
    cache = getattr(c, "_retained_cache", None)
    if cache is not None:
        return cache
    ev = c.ev

    def both(start_col, end_col):
        out = np.empty(2 * len(ev), float)
        out[0::2] = ev[start_col].to_numpy(float)
        out[1::2] = ev[end_col].to_numpy(float)
        return out

    ts = both("start_ms", "end_ms")
    x = both("start_gaze_point_x_adcs_px", "end_gaze_point_x_adcs_px")
    y = both("start_gaze_point_y_adcs_px", "end_gaze_point_y_adcs_px")
    order = np.argsort(ts, kind="stable")
    ts, x, y = (a[order] for a in (ts, x, y))
    keep = np.ones(len(ts), dtype=bool)
    keep[1:] = ts[1:] != ts[:-1]                 # unique retained timestamps, keep first
    cache = {"x": x[keep], "y": y[keep]}
    c._retained_cache = cache
    return cache


@task_feature
def gaze_path_length(c: TaskCtx):
    r = _retained_rows(c)
    ok = ~(np.isnan(r["x"]) | np.isnan(r["y"]))
    x, y = r["x"][ok], r["y"][ok]
    if len(x) < 10:
        return NAN
    return float(np.hypot(np.diff(x), np.diff(y)).sum())


# ------------------------------------------------------------------ KD row structure
def _nearest_line(y, line_y):
    return np.argmin(np.abs(np.asarray(y, float)[:, None] - np.asarray(line_y, float)[None, :]), axis=1)


def _robust_segmentation(fx, fy, dur, geo, params, title_index=None):
    """Robust line/row visits.

    Steps: nearest-line assignment (ties lower index), optional title exclusion, iterative merging
    of adjacent runs (|median y difference| < 0.5 line spacing and separating transition not RS/ILR;
    merged run assigned to the line with the larger fixation overlap, ties lower index), then
    rejection of runs with <2 fixations or <100 ms dwell. Rejected fixations are dropped and are
    not reassigned. Transitions used for merging are recomputed on the retained eligible sequence
    so a title run can never be merged into the first body line.
    """
    fx = np.asarray(fx, float)
    fy = np.asarray(fy, float)
    dur = np.asarray(dur, float)
    assign = _nearest_line(fy, geo["line_y"]) if fy.size else np.array([], dtype=int)
    keep = np.ones(fy.size, dtype=bool)
    if title_index is not None:
        keep = assign != int(title_index)
    x, y, d, assign = fx[keep], fy[keep], dur[keep], assign[keep]
    n = x.size
    if n == 0:
        return {"x": x, "y": y, "dur": d, "assign": assign, "visits": []}
    if n >= 2:
        _, _, _, cls = _transitions(x, y, geo, params)
    else:
        cls = np.array([], dtype=int)
    runs = [[int(assign[0]), 0, 0]]
    for i in range(1, n):
        if assign[i] == runs[-1][0]:
            runs[-1][2] = i
        else:
            runs.append([int(assign[i]), i, i])
    spacing = float(geo["line_spacing"])
    changed = True
    while changed:
        changed = False
        for r in range(len(runs) - 1):
            a, b = runs[r], runs[r + 1]
            sep = a[2]                                  # transition a.end -> b.start
            if sep < len(cls) and cls[sep] in (ILR, RS):
                continue
            ma = float(np.median(y[a[1]:a[2] + 1]))
            mb = float(np.median(y[b[1]:b[2] + 1]))
            if abs(mb - ma) < 0.5 * spacing:
                seg_assign = assign[a[1]:b[2] + 1]
                ca, cb = int((seg_assign == a[0]).sum()), int((seg_assign == b[0]).sum())
                if ca > cb:
                    line = a[0]
                elif cb > ca:
                    line = b[0]
                else:
                    line = min(a[0], b[0])
                runs[r:r + 2] = [[line, a[1], b[2]]]
                changed = True
                break
    visits = []
    for line, s, e in runs:
        nfix = e - s + 1
        dd = d[s:e + 1]
        dwell = float(np.nansum(dd)) if np.isfinite(dd).any() else 0.0
        if nfix >= 2 and dwell >= 100.0:
            visits.append({"line": int(line), "start": int(s), "end": int(e), "n": int(nfix)})
    return {"x": x, "y": y, "dur": d, "assign": assign, "visits": visits}


def _seg_sequence(seg):
    """Accepted visit fixations in task order -> (x, y, dur, line)."""
    xs, ys, ds, ls = [], [], [], []
    for v in seg["visits"]:
        sl = slice(v["start"], v["end"] + 1)
        xs.append(seg["x"][sl])
        ys.append(seg["y"][sl])
        ds.append(seg["dur"][sl])
        ls.append(np.full(v["n"], v["line"], dtype=int))
    if not xs:
        e = np.array([], dtype=float)
        return e, e, e, np.array([], dtype=int)
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(ds), np.concatenate(ls))


def _dwell_per_line(seg):
    """Sum of duration-valid fixation durations per visited line (accepted fixations only)."""
    x, y, d, line = _seg_sequence(seg)
    out = {}
    for li in np.unique(line):
        dd = d[line == li]
        dd = dd[~np.isnan(dd)]
        if dd.size:
            out[int(li)] = float(dd.sum())
    return out


@task_feature
def kd_row_dwell_cv(c: TaskCtx):
    seg = _robust_segmentation(c.fx, c.fy, c.fdur, c.geo, c.params)
    x, y, d, line = _seg_sequence(seg)
    if int(np.isfinite(d).sum()) < 10:                 # duration-valid accepted fixations only
        return NAN
    dwell = _dwell_per_line(seg)
    if len(dwell) < 3:
        return NAN
    return _sd_over_mean(np.asarray(list(dwell.values()), float))


# ------------------------------------------------------------------ common features
class SessionCtx:
    def __init__(self, ev: pd.DataFrame, tasks: list[str]):
        self.ev = ev
        self.tasks = tasks
        self.by_task = {t: ev[ev["trial_id"] == t] for t in tasks}
        self.fix = ev[ev["event_type"] == FIX]
        self.sac = ev[ev["event_type"] == SAC]


def session_px_per_deg(s: SessionCtx) -> float:
    """Within-session path-to-chord px/deg scale.

    q = d / amplitude_deg for Saccade rows with non-NaN amplitude, 1 <= amplitude <= 20 and a
    positive ADCS endpoint displacement; median(q) if >= 10 such saccades, otherwise repeat with
    0.5 <= amplitude <= 20; NaN if still fewer than 10.
    """
    sac = s.sac
    amp = sac["amplitude_deg"].to_numpy(float)
    x0 = sac["start_gaze_point_x_adcs_px"].to_numpy(float)
    y0 = sac["start_gaze_point_y_adcs_px"].to_numpy(float)
    x1 = sac["end_gaze_point_x_adcs_px"].to_numpy(float)
    y1 = sac["end_gaze_point_y_adcs_px"].to_numpy(float)
    d = np.hypot(x1 - x0, y1 - y0)
    ok = ~(np.isnan(amp) | np.isnan(d)) & np.isfinite(d) & (d > 0)
    q = np.divide(d, amp, out=np.full_like(d, NAN), where=(amp != 0))
    for lo in (1.0, 0.5):
        m = ok & (amp >= lo) & (amp <= 20.0)
        if int(m.sum()) >= 10:
            return float(np.median(q[m]))
    return NAN


@common_feature
def pupil_median_mm(s: SessionCtx):
    p = s.fix["event_pupil"].dropna().to_numpy(float)
    return float(np.median(p)) if len(p) >= 10 else NAN


@common_feature
def fix_amp_coupling(s: SessionCtx):
    amp, dur = [], []
    for task in s.tasks:
        d = s.by_task[task]
        d = d[d["event_type"] == FIX].iloc[1:]
        amp.append(d["saccadic_amplitude"].to_numpy(float))
        dur.append(d["duration_ms"].to_numpy(float))
    amp, dur = np.concatenate(amp), np.concatenate(dur)
    ok = ~(np.isnan(amp) | np.isnan(dur))
    return _spearman(amp[ok], dur[ok]) if ok.sum() >= 50 else NAN


# ------------------------------------------------------------------ KD card movement similarity
def _kd_card_points(df: pd.DataFrame):
    """Eligible KD card fixation sequence.

    Only Fixation rows; finite x/y, finite start and end timestamps, and finite positive per-event
    media width/height. Sorted by start_ms, end_ms, then original row index.
    """
    df = df[df["event_type"] == FIX]
    x = df["fix_x_mcs"].to_numpy(float)
    y = df["fix_y_mcs"].to_numpy(float)
    st = df["start_ms"].to_numpy(float)
    en = df["end_ms"].to_numpy(float)
    mw = df["start_media_width"].to_numpy(float)
    mh = df["start_media_height"].to_numpy(float)
    ok = (np.isfinite(x) & np.isfinite(y) & np.isfinite(st) & np.isfinite(en)
          & np.isfinite(mw) & np.isfinite(mh))
    ok &= (mw > 0) & (mh > 0)
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return np.array([]), np.array([])
    order = np.lexsort((idx, en[ok], st[ok]))      # primary start, then end, then original index
    return x[ok][order], y[ok][order]


def _kd_card_path(x, y):
    """Collapse zero-length arc-length knots, return (x, y, arc, total length) or None."""
    if x.size < 2:
        return None
    knots = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))
    keep = np.concatenate(([True], np.diff(knots) > 0))
    xx, yy, ss = x[keep], y[keep], knots[keep]
    if ss.size < 2:
        return None
    total = float(ss[-1])
    if not np.isfinite(total) or total <= 0:
        return None
    return xx, yy, ss, total


def _kd_pair_similarity(pa, pb, n_points):
    xa, ya, sa, la = pa
    xb, yb, sb, lb = pb
    ua = np.linspace(0.0, la, n_points)
    ub = np.linspace(0.0, lb, n_points)
    xia, yia = np.interp(ua, sa, xa), np.interp(ua, sa, ya)
    xib, yib = np.interp(ub, sb, xb), np.interp(ub, sb, yb)
    vax, vay = np.diff(xia), np.diff(yia)
    vbx, vby = np.diff(xib), np.diff(yib)
    na, nb = np.hypot(vax, vay), np.hypot(vbx, vby)
    mask = np.isfinite(na) & np.isfinite(nb) & (na > 0) & (nb > 0)
    if not mask.any():
        return NAN
    cosang = (vax[mask] * vbx[mask] + vay[mask] * vby[mask]) / (na[mask] * nb[mask])
    direction = (float(np.mean(np.clip(cosang, -1.0, 1.0))) + 1.0) / 2.0
    # Length uses the full path length after resampling: the sum of segment lengths between the N
    # aligned points, not the source polyline length.
    la_res = float(np.hypot(np.diff(xia), np.diff(yia)).sum())
    lb_res = float(np.hypot(np.diff(xib), np.diff(yib)).sum())
    if not (np.isfinite(la_res) and np.isfinite(lb_res) and la_res > 0 and lb_res > 0):
        return NAN
    length = 1.0 - abs(la_res - lb_res) / max(la_res, lb_res)
    if not (np.isfinite(direction) and np.isfinite(length)):
        return NAN
    return float((direction + length) / 2.0)


@common_feature
def kd_card_movement_similarity(s: SessionCtx):
    cards = ["KD_demo", "KD_1", "KD_2", "KD_3"]
    points = {}
    for t in cards:
        x, y = _kd_card_points(s.by_task[t])
        if x.size < 10:
            return NAN
        points[t] = (x, y)
    paths = {t: _kd_card_path(*points[t]) for t in cards}
    sims = []
    for i, a in enumerate(cards):
        for b in cards[i + 1:]:
            if paths[a] is None or paths[b] is None:
                return NAN
            n_points = min(points[a][0].size, points[b][0].size)
            val = _kd_pair_similarity(paths[a], paths[b], n_points)
            if not np.isfinite(val):
                return NAN
            sims.append(val)
    return float(np.mean(sims)) if len(sims) == 6 else NAN


# total_* are computed from the task columns after task features are known.
DERIVED_COMMON = {"total_duration_s": "task_duration_s", "total_fixation_count": "fix_count"}


def assert_registry_complete(spec: dict) -> None:
    task_names = {f["name"] for f in spec["task_families"]}
    common_names = {f["name"] for f in spec["common_features"]}
    assert task_names == set(TASK_FUNCS), (task_names ^ set(TASK_FUNCS))
    assert common_names == set(COMMON_FUNCS) | set(DERIVED_COMMON), (common_names ^ set(COMMON_FUNCS))


# ------------------------------------------------------------------ session level
def compute_session_features(events: pd.DataFrame, spec: dict) -> dict:
    """events: DataFrame with exactly EVENT_COLUMNS (one row per event). Returns {column: value}."""
    extra = [c for c in events.columns if c not in EVENT_COLUMNS]
    if extra:
        raise ValueError(f"non-event columns passed to feature code: {extra}")
    tasks = spec["globals"]["input"]["tasks"]
    ev = events[events["trial_id"].isin(tasks)]
    parts = []
    for task in tasks:                 # stable sort: start_ms then end_ms
        parts.append(ev[ev["trial_id"] == task].sort_values(["start_ms", "end_ms"], kind="mergesort"))
    ev = pd.concat(parts, ignore_index=True) if parts else ev
    ev = add_pupil_columns(ev)
    sctx = SessionCtx(ev, tasks)
    spd = session_px_per_deg(sctx)
    ctx_by_task = {t: TaskCtx(ev[ev["trial_id"] == t], t, spec) for t in tasks}
    for ctx in ctx_by_task.values():
        ctx.session_px_per_deg = spd
    out: dict = {}
    for fam in spec["task_families"]:
        fn = TASK_FUNCS[fam["name"]]
        for task in fam.get("tasks", tasks):
            out[f"{fam['name']}__{task}"] = _f(fn(ctx_by_task[task]))
    for common in spec["common_features"]:
        name = common["name"]
        if name in DERIVED_COMMON:
            vals = [out[f"{DERIVED_COMMON[name]}__{task}"] for task in tasks]
            out[name] = float(np.sum(vals)) if not np.isnan(vals).any() else NAN
        else:
            out[name] = _f(COMMON_FUNCS[name](sctx))
    return out


def read_events(path: Path) -> pd.DataFrame:
    """Read only the event columns of a gaze file (metadata columns are never loaded)."""
    df = pd.read_csv(path, usecols=EVENT_COLUMNS)
    return df[EVENT_COLUMNS]


def build_feature_table(participants: pd.DataFrame, file_dir: Path, spec: dict) -> pd.DataFrame:
    rows = []
    for _, meta in participants.iterrows():
        feats = compute_session_features(
            read_events(Path(file_dir) / f"{meta['session_id']}.csv"), spec
        )
        rows.append({**{c: meta[c] for c in META_COLUMNS}, **feats})
    return pd.DataFrame(rows, columns=META_COLUMNS + feature_names(spec))


def _norm(text) -> str:
    return " ".join(str(text).split())


def feature_dictionary(spec: dict) -> pd.DataFrame:
    records = []
    for d in feature_defs(spec):
        records.append({
            "name": d["column"],
            "family": d["family"],
            "scope": d["scope"],
            "task": d["task"],
            "formula": _norm(d["formula"]),
            "unit": d["unit"],
            "required_inputs": ";".join(d["required_inputs"]),
            "min_events": _norm(d["min_events"]),
            "missing_value_handling": _norm(d["missing_value_handling"]),
        })
    return pd.DataFrame(records)


def write_feature_outputs(paths: Paths, spec: dict | None = None) -> pd.DataFrame:
    """Compute the feature table and write it plus the dictionary under ``paths.output_dir``."""
    if spec is None:
        spec = load_spec()
    assert_registry_complete(spec)
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    # Participants are read only for the six output metadata columns; feature code never sees them.
    participants = pd.read_csv(paths.participants, usecols=META_COLUMNS)
    meta = participants[META_COLUMNS].copy()
    meta["group_code"] = meta["group_code"].astype(int)
    table = build_feature_table(meta, paths.file_dir, spec)
    assert len(table) == len(meta)
    assert len(feature_names(spec)) == spec["n_columns_total"] == 125
    table.to_csv(paths.output_dir / "participant_features.csv", index=False)
    feature_dictionary(spec).to_csv(paths.output_dir / "feature_dictionary.csv", index=False)
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compute the 125-column CN/MCI/AD gaze feature table."
    )
    parser.add_argument("--config", type=Path, default=SPEC_PATH,
                        help="feature catalogue YAML (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory override (default: io.output_dir)")
    parser.add_argument("--participants", type=Path, default=None,
                        help="participants CSV override (default: io.participants)")
    parser.add_argument("--file-dir", type=Path, default=None,
                        help="gaze file directory override (default: io.file_dir)")
    args = parser.parse_args(argv)
    spec = load_spec(args.config)
    paths = load_paths(
        spec,
        out_override=args.out,
        participants_override=args.participants,
        file_dir_override=args.file_dir,
    )
    table = write_feature_outputs(paths, spec)
    print(f"wrote {len(table)} rows x {len(table.columns)} columns to {paths.output_dir}")


if __name__ == "__main__":
    main()
