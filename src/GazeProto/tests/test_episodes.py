"""Subject index, allocator pools, fallback order and determinism."""
from __future__ import annotations

import numpy as np
import pytest

from GazeProto import episodes as ep


def make_index(n0=40, n1=40, n_mixed=0, sessions=2):
    subjects, labels = [], []
    for i in range(n0):
        subjects += [f"c{i}"] * sessions
        labels += [0] * sessions
    for i in range(n1):
        subjects += [f"p{i}"] * sessions
        labels += [1] * sessions
    for i in range(n_mixed):
        subjects += [f"m{i}", f"m{i}", f"m{i}"]
        labels += [0, 1, 1]
    return ep.build_subject_index(subjects, labels), np.array(subjects), np.array(labels)


def test_build_subject_index_pools():
    index, subjects, labels = make_index(3, 2, 2)
    assert index.pool0 == ("c0", "c1", "c2") and index.pool1 == ("p0", "p1")
    assert index.mixed == ("m0", "m1")
    assert index.n_subjects == 7
    m0 = index.sessions["m0"]
    assert (labels[m0[0]] == 0).all() and (labels[m0[1]] == 1).all()
    assert len(m0[1]) == 2 and len(m0[0]) == 1
    assert all(subjects[p] == "m0" for p in np.concatenate([m0[0], m0[1]]))


def test_episode_has_56_unique_subjects_and_correct_labels():
    index, subjects, labels = make_index(40, 40)
    rng = np.random.default_rng(0)
    e = ep.sample_episode(index, rng, 12, 16)
    assert e is not None and (e.k, e.q) == (12, 16)
    assert len(e.support_idx) == 24 and len(e.query_idx) == 32
    used = subjects[np.concatenate([e.support_idx, e.query_idx])]
    assert len(set(used.tolist())) == 56 == len(used)
    assert (labels[e.support_idx] == e.support_y).all()
    assert (labels[e.query_idx] == e.query_y).all()
    assert e.support_y.tolist() == [0] * 12 + [1] * 12 and e.query_y.tolist() == [0] * 16 + [1] * 16
    assert len(set(e.subjects)) == 56


def test_mixed_subject_gets_one_class_and_matching_session():
    # 28 per class needed; 20 own for each class, 16 mixed cover both deficits of 8
    index, subjects, labels = make_index(20, 20, 16)
    for seed in range(30):
        e = ep.sample_episode(index, np.random.default_rng(seed), 12, 16)
        assert e is not None
        idx = np.concatenate([e.support_idx, e.query_idx])
        ys = np.concatenate([e.support_y, e.query_y])
        assert (labels[idx] == ys).all()                       # session carries assigned label
        assert len(set(subjects[idx].tolist())) == 56          # never twice
        mixed_used = [s for s in subjects[idx] if s.startswith("m")]
        assert len(mixed_used) == 16                           # all mixed needed here


def test_none_when_mixed_cannot_cover_deficits():
    index, _, _ = make_index(20, 20, 15)   # deficits 8+8=16 > 15
    assert ep.sample_episode(index, np.random.default_rng(0), 12, 16) is None
    assert ep.allocate_subjects(index, 28, np.random.default_rng(0)) is None


def test_build_schedule_steps_down_one_at_a_time():
    schedule = ep.build_schedule(12, 16, 4, 8)
    assert schedule == ([(12, q) for q in range(16, 3, -1)] + [(k, 4) for k in (11, 10, 9, 8)])
    assert len(schedule) == 17 and schedule[0] == (12, 16) and schedule[-1] == (8, 4)
    assert ep.build_schedule(3, 3, 2, 2) == [(3, 3), (3, 2), (2, 2)]
    with pytest.raises(ValueError):
        ep.build_schedule(12, 16, 17, 8)


def test_fallback_order_q_then_k_then_none():
    schedule = ep.build_schedule(12, 16, 4, 8)
    rng = np.random.default_rng(0)
    index, *_ = make_index(28, 28)
    assert (lambda e: (e.k, e.q))(ep.sample_episode_with_fallback(index, rng, schedule)) == (12, 16)
    index, *_ = make_index(27, 40)          # class 0 short for 28, 27 = 12 + 15
    e = ep.sample_episode_with_fallback(index, rng, schedule)
    assert (e.k, e.q) == (12, 15)
    index, *_ = make_index(16, 40)          # 12 + 4
    e = ep.sample_episode_with_fallback(index, rng, schedule)
    assert (e.k, e.q) == (12, 4)
    index, *_ = make_index(15, 40)          # < 16 but >= 15: K steps down to 11
    e = ep.sample_episode_with_fallback(index, rng, schedule)
    assert (e.k, e.q) == (11, 4)
    index, *_ = make_index(12, 40)          # 8 + 4
    e = ep.sample_episode_with_fallback(index, rng, schedule)
    assert (e.k, e.q) == (8, 4)
    assert len(set(e.subjects)) == 24
    index, *_ = make_index(11, 40)          # < 12
    assert ep.sample_episode_with_fallback(index, rng, schedule) is None


def test_fallback_uses_mixed_before_dropping():
    index, *_ = make_index(10, 40, 2)       # 10 + 2 mixed = 12 class-0 subjects
    e = ep.sample_episode_with_fallback(index, np.random.default_rng(1),
                                        ep.build_schedule(12, 16, 4, 8))
    assert e is not None and (e.k, e.q) == (8, 4)   # 12 class-0 subjects: only K+Q=12 fits


def test_determinism_under_seed():
    index, *_ = make_index(40, 40, 3)
    a = ep.sample_episode(index, np.random.default_rng(5), 12, 16)
    b = ep.sample_episode(index, np.random.default_rng(5), 12, 16)
    c = ep.sample_episode(index, np.random.default_rng(6), 12, 16)
    assert np.array_equal(a.support_idx, b.support_idx)
    assert np.array_equal(a.query_idx, b.query_idx)
    assert a.subjects == b.subjects
    assert not np.array_equal(a.support_idx, c.support_idx)


def test_only_given_rows_are_sampled():
    index, subjects, _ = make_index(40, 40)
    e = ep.sample_episode(index, np.random.default_rng(0), 12, 16)
    assert np.concatenate([e.support_idx, e.query_idx]).max() < len(subjects)
