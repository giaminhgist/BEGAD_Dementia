"""Episode sampling: 2-way episodes whose subjects are globally unique.

Each episode uses ``2 * (K + Q)`` different subjects (28 per class for K=12, Q=16 gives 56):
no subject appears twice, neither across the two classes nor across support and query.
Every subject contributes exactly one session, drawn from its sessions that carry the
subject's assigned label. A subject with both CN and case sessions inside the fit
("mixed") is used for exactly one class per episode.

All positions are local to the arrays given to :func:`build_subject_index` (the fit's
training rows); nothing outside those rows can be sampled.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class SubjectIndex:
    sessions: dict[str, dict[int, np.ndarray]]   # subject -> label -> positions
    pool0: tuple[str, ...]                        # subjects with only label-0 sessions
    pool1: tuple[str, ...]                        # subjects with only label-1 sessions
    mixed: tuple[str, ...]                        # subjects with both labels

    @property
    def n_subjects(self) -> int:
        return len(self.sessions)


@dataclass(frozen=True)
class Episode:
    support_idx: np.ndarray    # (2K,) positions, class 0 block then class 1 block
    support_y: np.ndarray
    query_idx: np.ndarray      # (2Q,)
    query_y: np.ndarray
    k: int
    q: int
    subjects: tuple[str, ...]  # all 2(K+Q) subjects used


def build_subject_index(subject_ids: Sequence, y: Sequence[int]) -> SubjectIndex:
    """Group session positions by subject and label; split subjects into the three pools."""
    subject_ids = np.asarray(subject_ids).astype(str)
    y = np.asarray(y).astype(int)
    sessions: dict[str, dict[int, np.ndarray]] = {}
    for subject in sorted(set(subject_ids.tolist())):
        rows = np.flatnonzero(subject_ids == subject)
        sessions[subject] = {int(label): rows[y[rows] == label]
                             for label in (0, 1) if (y[rows] == label).any()}
    pool0 = tuple(s for s, d in sessions.items() if set(d) == {0})
    pool1 = tuple(s for s, d in sessions.items() if set(d) == {1})
    mixed = tuple(s for s, d in sessions.items() if set(d) == {0, 1})
    return SubjectIndex(sessions, pool0, pool1, mixed)


def _deficits(index: SubjectIndex, n_per_class: int) -> tuple[int, int]:
    return (max(0, n_per_class - len(index.pool0)), max(0, n_per_class - len(index.pool1)))


def allocate_subjects(index: SubjectIndex, n_per_class: int, rng: np.random.Generator,
                      max_retries: int = 20) -> tuple[list[str], list[str]] | None:
    """``n_per_class`` distinct subjects for each class, or ``None`` if impossible.

    Own pool first (random subset), then the mixed pool covers each class's deficit with
    disjoint slices of one shuffled mixed list, so every mixed subject serves one class.
    The two class sets are disjoint by construction (own pools are disjoint from each other
    and from the mixed pool; the two mixed slices do not overlap), so the retry loop below is
    a defensive no-op guard: it never repeats today. It is kept (with the spec's 20 tries)
    so a future change to the allocation cannot silently return overlapping classes.
    ``None`` if the mixed pool cannot cover both deficits.
    """
    deficit0, deficit1 = _deficits(index, n_per_class)
    if deficit0 + deficit1 > len(index.mixed):
        return None
    for _ in range(max_retries):
        mixed = list(index.mixed)
        rng.shuffle(mixed)
        picks = []
        for pool, deficit, offset in ((index.pool0, deficit0, 0),
                                      (index.pool1, deficit1, deficit0)):
            own = list(pool)
            rng.shuffle(own)
            chosen = own[:n_per_class] + mixed[offset:offset + deficit]
            rng.shuffle(chosen)
            picks.append(chosen)
        if not set(picks[0]) & set(picks[1]):  # always true, see docstring
            return picks[0], picks[1]
    return None


def sample_episode(index: SubjectIndex, rng: np.random.Generator, k: int, q: int,
                   max_retries: int = 20) -> Episode | None:
    """One episode with ``k`` support and ``q`` query subjects per class, or ``None``."""
    allocation = allocate_subjects(index, k + q, rng, max_retries)
    if allocation is None:
        return None
    support, query, subjects = {}, {}, []
    for label, chosen in enumerate(allocation):
        positions = [int(rng.choice(index.sessions[s][label])) for s in chosen]
        support[label], query[label] = positions[:k], positions[k:]
        subjects.extend(chosen)
    support_idx = np.array(support[0] + support[1], dtype=np.int64)
    query_idx = np.array(query[0] + query[1], dtype=np.int64)
    return Episode(
        support_idx=support_idx,
        support_y=np.array([0] * k + [1] * k, dtype=np.int64),
        query_idx=query_idx,
        query_y=np.array([0] * q + [1] * q, dtype=np.int64),
        k=k, q=q, subjects=tuple(subjects))


def sample_episode_with_fallback(index: SubjectIndex, rng: np.random.Generator,
                                 schedule: Sequence[tuple[int, int]],
                                 max_retries: int = 20) -> Episode | None:
    """Try ``(K, Q)`` pairs in order (full size first); ``None`` drops the episode."""
    for k, q in schedule:
        episode = sample_episode(index, rng, int(k), int(q), max_retries)
        if episode is not None:
            return episode
    return None


def build_schedule(k: int, q: int, q_min: int, k_min: int) -> list[tuple[int, int]]:
    """Full size, then one-step fallbacks: Q-1, ..., ``q_min`` at fixed K, then
    K-1, ..., ``k_min`` at ``q_min``. Example (12, 16, 4, 8): (12,16), (12,15), ..., (12,4),
    (11,4), ..., (8,4)."""
    k, q, q_min, k_min = int(k), int(q), int(q_min), int(k_min)
    if not (1 <= q_min <= q and 1 <= k_min <= k):
        raise ValueError(f"need 1 <= q_min <= q and 1 <= k_min <= k, got "
                         f"k={k} q={q} k_min={k_min} q_min={q_min}")
    return ([(k, size) for size in range(q, q_min - 1, -1)]
            + [(size, q_min) for size in range(k - 1, k_min - 1, -1)])
