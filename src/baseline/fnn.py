"""Small PyTorch MLP with a scikit-learn estimator interface.

The estimator owns its preprocessing (median impute, drop constants, standardise) so that
preprocessing can be fitted on the inner-train part only, after the subject-grouped
early-stopping holdout has been taken out.
"""
from __future__ import annotations

import copy
import random
import warnings

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

torch.set_num_threads(1)


def grouped_holdout(y, groups, val_frac: float, seed: int):
    """Subject-disjoint (train_idx, holdout_idx) with both classes in both parts, or None."""
    if groups is None:
        return None
    try:
        val_frac = float(val_frac)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(val_frac) or val_frac <= 0:
        return None
    y, groups = np.asarray(y), np.asarray(groups)
    n_groups = len(np.unique(groups))
    # Clamp before rounding: 1 / val_frac overflows to inf for subnormal val_frac. An
    # infeasible holdout returns None below, so the caller uses the fixed-epoch fallback.
    n_splits = max(2, int(round(min(1.0 / val_frac, float(n_groups)))))
    if n_groups < n_splits:
        return None
    try:
        with warnings.catch_warnings():
            # The splitter only complains about classes smaller than n_splits; a split without
            # both classes in both parts is rejected below anyway.
            warnings.filterwarnings(
                "ignore", message="The least populated class in y has only",
                category=UserWarning, module=r"sklearn\.model_selection\._split")
            splits = list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
                          .split(np.zeros(len(y)), y, groups))
    except ValueError:
        return None
    for tr, va in splits:
        if len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2:
            assert not set(groups[tr]) & set(groups[va])
            return tr, va
    return None


def _preprocessor() -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("var", VarianceThreshold(0.0)),
                     ("scaler", StandardScaler())])


class FNNClassifier(ClassifierMixin, BaseEstimator):
    """MLP for binary classification on raw (unscaled, NaN-allowed) features.

    BCEWithLogits with pos_weight = n_neg / n_pos, AdamW, dropout. Early stopping uses a
    subject-grouped holdout of the training data (fit(..., groups=...)); preprocessing is fitted on the
    remaining rows only. If no valid grouped holdout exists (no groups, too few subjects, a class
    missing), the net is trained for a fixed `fixed_epochs` without early stopping and preprocessing is
    fitted on all training rows. With early stopping, `val_losses_`, `best_epoch_` and `best_loss_`
    record the holdout trace, the restored epoch and its loss; they are empty/None in the fallback.
    """

    def __init__(self, hidden=(32,), dropout=0.2, weight_decay=1e-4, lr=1e-3, max_epochs=300,
                 patience=20, batch_size=32, val_frac=0.2, fixed_epochs=100, random_state=0):
        self.hidden = hidden
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.lr = lr
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.val_frac = val_frac
        self.fixed_epochs = fixed_epochs
        self.random_state = random_state

    def _build(self, n_in: int) -> nn.Module:
        layers, d = [], n_in
        for h in self.hidden:
            layers += [nn.Linear(d, int(h)), nn.ReLU(), nn.Dropout(self.dropout)]
            d = int(h)
        layers.append(nn.Linear(d, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y, groups=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).astype(np.int64)
        self.classes_ = np.array([0, 1])
        seed = int(self.random_state or 0)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        split = grouped_holdout(y, groups, self.val_frac, seed)
        self.early_stopping_ = split is not None
        if split is None:
            tr, va = np.arange(len(y)), None
        else:
            tr, va = split
        self.train_idx_, self.holdout_idx_ = tr, va

        self.pre_ = _preprocessor().fit(X[tr])
        Xtr = torch.from_numpy(self.pre_.transform(X[tr]).astype(np.float32))
        ytr = torch.from_numpy(y[tr]).float()
        if va is not None:
            Xva = torch.from_numpy(self.pre_.transform(X[va]).astype(np.float32))
            yva = torch.from_numpy(y[va]).float()

        n_pos = max(int(ytr.sum().item()), 1)
        n_neg = max(len(ytr) - n_pos, 1)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos))
        self.model_ = self._build(Xtr.shape[1])
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        gen = torch.Generator().manual_seed(seed)

        n_epochs = int(self.max_epochs) if va is not None else int(self.fixed_epochs)
        self.val_losses_: list[float] = []
        self.best_epoch_, self.best_loss_ = None, None
        best, best_state, bad = np.inf, None, 0
        for epoch in range(n_epochs):
            self.model_.train()
            perm = torch.randperm(len(Xtr), generator=gen)
            for i in range(0, len(perm), int(self.batch_size)):
                idx = perm[i:i + int(self.batch_size)]
                opt.zero_grad()
                loss_fn(self.model_(Xtr[idx]).squeeze(1), ytr[idx]).backward()
                opt.step()
            if va is None:
                continue
            self.model_.eval()
            with torch.no_grad():
                vloss = loss_fn(self.model_(Xva).squeeze(1), yva).item()
            self.val_losses_.append(vloss)
            if vloss < best - 1e-6:
                best, best_state, bad = vloss, copy.deepcopy(self.model_.state_dict()), 0
                self.best_epoch_, self.best_loss_ = epoch, vloss
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict_proba(self, X):
        Xt = torch.from_numpy(self.pre_.transform(np.asarray(X, dtype=np.float64)).astype(np.float32))
        with torch.no_grad():
            p = torch.sigmoid(self.model_(Xt).squeeze(1)).numpy().astype(np.float64)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
