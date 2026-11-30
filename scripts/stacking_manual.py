"""Manual, checkpointable re-implementation of ``StackingForecaster.fit``.

Why this exists (2026-11-26): the chunked recent-split runner checkpoints
every stage, but a single ``StackingForecaster.fit`` holds EIGHT large tree
ensembles in memory at once (4 regressors inside sklearn's
``StackingRegressor`` + 4 classifiers inside ``_SoftVotingClassifier``) and
takes ~20 minutes. On this box (a few hundred MB free) those fits are
silently memory-killed — the train-stage fits eventually survived, the dev
refits (47,079 rows) kept dying at ``dev_123``. This module decomposes the
SAME fit into small units, each fitting at most ONE tree model at a time
and saving its outputs to disk, so a chunked runner can checkpoint and
resume between units.

Fidelity contract — numerically identical to sklearn, by construction:

  * Members come from ``forecasters._tree_members(seed, kind)`` — the exact
    same constructors, hyperparameters and ``random_state`` the real
    ``StackingForecaster`` uses. Nothing is re-tuned here.
  * Regressor OOF predictions replicate ``StackingRegressor(cv=3)``:
    sklearn resolves ``cv=3`` for a regressor to ``KFold(n_splits=3,
    shuffle=False)`` over the rows IN ORDER, and ``cross_val_predict``
    fits a fresh clone of each member on each fold-train block and
    predicts the held-out block. ``fit_oof_unit`` does exactly that, one
    (member, fold) at a time, building a fresh member per fold (a fresh
    ``_tree_members`` object is the equivalent of sklearn's clone: same
    hyperparameters, same seed, unfitted).
  * The meta-learner is ``Ridge(alpha=10.0)`` with all other defaults,
    fitted on the (n x 4) out-of-fold matrix vs ``y_ret`` — the same
    matrix sklearn stacks (columns in ``_tree_members`` order:
    rf, xgb, lgbm, et) and the same target.
  * Final regressor members are fitted on the FULL training data, exactly
    as ``StackingRegressor`` refits its clones after the OOF pass.
    Prediction = ``Ridge.predict`` of the stacked member predictions
    (``passthrough=False``), via ``_ManualStackingRegressor``.
  * The classifier is the project's own ``_SoftVotingClassifier``: each of
    the 4 clf members fitted on the full training data, ``predict_proba``
    = mean of member P(class 1) with the 0.5 fallback when class 1 is
    absent, returned as ``column_stack([1 - up, up])``. The whole-fit
    helper literally reuses that class; the unit functions reuse its
    per-member probability rule (``_member_p_up``).
  * Inputs: sklearn validates X to a float ndarray before its members see
    it, so every unit here converts X with ``np.asarray(X, dtype=float)``
    (the panel's features are all float64, so this is value-preserving)
    and indexes rows positionally. The API is data-agnostic — any X/y of
    any size (train fits, dev refits, subsamples) goes through the same
    code path.

Unit API (one call = one checkpointable chunk; ``out_dir`` is one
directory per (stage, seed), e.g. ``chunks/stack_train_42/``):

  fit_oof_unit(seed, member, fold, X, y_ret, out_dir) -> Path
      Fit ONE reg member on ONE fold's train block; save the held-out
      block's predictions to ``oof_{member}_fold{fold}.npz``
      (keys: ``idx`` = held-out row positions, ``pred``).
      12 units per seed (4 members x 3 folds).
  fit_meta_unit(y_ret, out_dir) -> Path
      Assemble the OOF matrix from the 12 saved units (saved as
      ``oof_matrix.npz`` for inspection), fit Ridge(alpha=10.0), save it
      to ``meta.joblib``. Raises if any OOF cell is missing.
  fit_final_reg_unit(seed, member, X, y_ret, X_pred, out_dir) -> Path
      Fit ONE reg member on the FULL training data; save the fitted
      member to ``reg_{member}.joblib`` and its predictions on ``X_pred``
      to ``regpred_{member}.npz`` (key ``pred``). 4 units per seed.
  fit_clf_unit(seed, member, X, y_up, X_pred, out_dir) -> Path
      Fit ONE clf member on the FULL training data; save the fitted
      member to ``clf_{member}.joblib`` and its P(class 1) on ``X_pred``
      (soft-voting rule, 0.5 fallback) to ``clfprob_{member}.npz``
      (key ``prob``). 4 units per seed.
  combine_saved_predictions(out_dir) -> (pred, prob)
      Score step: stack the 4 saved ``regpred`` arrays, apply the saved
      Ridge meta -> return predictions; average the 4 saved ``clfprob``
      arrays -> P(up). Exactly what the assembled forecaster predicts on
      the same ``X_pred``.
  load_manual_stacking(out_dir, seed=42, base_rate=None)
      -> ManualStackingForecaster assembled from the saved joblibs
      (4 reg members + Ridge meta + 4 clf members), exposing the same
      ``predict_return`` / ``predict_up_probability`` / ``base_rate_``
      interface as ``StackingForecaster``. ``base_rate_`` is not stored
      in the units (it is just ``mean(y_up)``); pass it if known, else
      it stays at the BaseForecaster default of 0.5 and the caller (the
      runner tracks base rates in its state) should set it.

Whole-fit helper (verification / small jobs, NOT checkpointed):

  fit_manual_stacking(seed, X, y_ret, y_up) -> ManualStackingForecaster
      Runs all units in-process and returns the fitted forecaster.

Suggested chunk ids for a runner (per seed, per stage):
  fit_stack_oof_{member}_f{fold}  -> fit_oof_unit
  fit_stack_meta                  -> fit_meta_unit
  fit_stack_reg_{member}          -> fit_final_reg_unit (X_pred = the
                                     split whose predictions the stage
                                     must checkpoint, e.g. validation)
  fit_stack_clf_{member}          -> fit_clf_unit
  score_stack                     -> combine_saved_predictions

Pickling note: ``ManualStackingForecaster`` and
``_ManualStackingRegressor`` live in this module, so a joblib dump of a
fitted forecaster can only be loaded while ``scripts/`` is importable
(it is ``sys.path[0]`` for any script run from ``scripts/``).

Parity is verified by scripts/verify_manual_stacking.py against the real
StackingForecaster on a 3,000-row subsample (max abs diff < 1e-9).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from stockvision.models.forecasters import (BaseForecaster, StackingForecaster,
                                            _SoftVotingClassifier, _tree_members)

# Column order of the meta-learner's input — the order _tree_members
# returns, which is also the column order sklearn stacks OOF predictions in.
MEMBER_NAMES: tuple[str, ...] = ("rf", "xgb", "lgbm", "et")
CV_SPLITS = 3          # StackingRegressor(cv=3)
RIDGE_ALPHA = 10.0     # StackingForecaster's final_estimator=Ridge(alpha=10.0)


# ---------------------------------------------------------------- helpers
def _X(X) -> np.ndarray:
    """X as the float ndarray sklearn's members actually see."""
    return np.asarray(X, dtype=float)


def _yr(y) -> np.ndarray:
    return np.asarray(y, dtype=float)


def _yu(y) -> np.ndarray:
    return np.asarray(y)


def _fresh_member(seed: int, kind: str, name: str, overrides: dict | None = None):
    """One unfitted member, built by the project's own _tree_members —
    the equivalent of the fresh clone sklearn fits in each unit of work.
    ``overrides`` (Cycle 4) is the full {member: params} dict forwarded
    to _tree_members; only this member's entry is applied."""
    return dict(_tree_members(seed, kind, overrides))[name]


def fold_indices(n: int, cv: int = CV_SPLITS) -> list:
    """The (train_idx, test_idx) blocks of KFold(n_splits=3,
    shuffle=False) — the splitter check_cv(3) gives StackingRegressor."""
    return list(KFold(n_splits=cv, shuffle=False).split(np.zeros(n)))


def _member_p_up(member, X) -> np.ndarray:
    """P(class 1) of one fitted classifier, with _SoftVotingClassifier's
    fallback: 0.5 for every row when class 1 is absent from its classes."""
    p = member.predict_proba(X)
    cls = list(member.classes_)
    return p[:, cls.index(1)] if 1 in cls else np.full(len(X), 0.5)


def _out(out_dir) -> Path:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- units
def fit_oof_unit(seed: int, member: str, fold: int, X, y_ret, out_dir, overrides: dict | None = None) -> Path:
    """Fit ONE regressor member on ONE fold's train block and checkpoint
    its predictions on that fold's held-out block.

    Saves ``oof_{member}_fold{fold}.npz`` with keys ``idx`` (held-out row
    positions, in the original row order) and ``pred``. One tree model in
    memory at a time; the fitted fold model is discarded, exactly as
    cross_val_predict discards it after predicting the block.
    """
    X, y = _X(X), _yr(y_ret)
    train_idx, test_idx = fold_indices(len(X))[fold]
    est = _fresh_member(seed, "reg", member, overrides)
    est.fit(X[train_idx], y[train_idx])
    pred = np.asarray(est.predict(X[test_idx]), dtype=float)
    path = _out(out_dir) / f"oof_{member}_fold{fold}.npz"
    np.savez(path, idx=test_idx, pred=pred)
    return path


def assemble_oof_matrix(out_dir, n: int) -> np.ndarray:
    """Rebuild the (n x 4) out-of-fold matrix from the 12 saved OOF
    units, columns in MEMBER_NAMES order. Raises ValueError if any cell
    was never written (a missing unit must fail loudly, not silently
    feed NaNs to the Ridge)."""
    d = Path(out_dir)
    oof = np.full((n, len(MEMBER_NAMES)), np.nan)
    for j, name in enumerate(MEMBER_NAMES):
        for fold in range(CV_SPLITS):
            z = np.load(d / f"oof_{name}_fold{fold}.npz")
            oof[z["idx"], j] = z["pred"]
    if np.isnan(oof).any():
        missing = int(np.isnan(oof).sum())
        raise ValueError(f"OOF matrix incomplete: {missing} cells missing in {d}")
    return oof


def fit_meta_unit(y_ret, out_dir, alpha: float = RIDGE_ALPHA) -> Path:
    """Fit the Ridge(alpha) meta-learner on the assembled OOF
    matrix vs y_ret and save it to ``meta.joblib`` (the OOF matrix is
    also saved to ``oof_matrix.npz`` for inspection). No tree model is
    fitted here — this unit is pure linear algebra on saved arrays.
    ``alpha`` defaults to RIDGE_ALPHA (10.0, the production value);
    Cycle 4 passes other values for its alpha variants."""
    y = _yr(y_ret)
    d = _out(out_dir)
    oof = assemble_oof_matrix(d, len(y))
    np.savez(d / "oof_matrix.npz", oof=oof)
    meta = Ridge(alpha=alpha).fit(oof, y)
    path = d / "meta.joblib"
    joblib.dump(meta, path)
    return path


def fit_final_reg_unit(seed: int, member: str, X, y_ret, X_pred, out_dir, overrides: dict | None = None) -> Path:
    """Fit ONE regressor member on the FULL training data (the refit
    StackingRegressor performs after the OOF pass). Saves the fitted
    member to ``reg_{member}.joblib`` and its predictions on ``X_pred``
    to ``regpred_{member}.npz`` (key ``pred``)."""
    X, y = _X(X), _yr(y_ret)
    est = _fresh_member(seed, "reg", member, overrides)
    est.fit(X, y)
    d = _out(out_dir)
    path = d / f"reg_{member}.joblib"
    joblib.dump(est, path)
    np.savez(d / f"regpred_{member}.npz",
             pred=np.asarray(est.predict(_X(X_pred)), dtype=float))
    return path


def fit_clf_unit(seed: int, member: str, X, y_up, X_pred, out_dir, overrides: dict | None = None) -> Path:
    """Fit ONE classifier member on the FULL training data (one quarter
    of _SoftVotingClassifier.fit). Saves the fitted member to
    ``clf_{member}.joblib`` and its P(class 1) on ``X_pred`` — under the
    soft-voting rule, 0.5 fallback included — to ``clfprob_{member}.npz``
    (key ``prob``)."""
    X, y = _X(X), _yu(y_up)
    est = _fresh_member(seed, "clf", member, overrides)
    est.fit(X, y)
    d = _out(out_dir)
    path = d / f"clf_{member}.joblib"
    joblib.dump(est, path)
    np.savez(d / f"clfprob_{member}.npz", prob=_member_p_up(est, _X(X_pred)))
    return path


def combine_saved_predictions(out_dir) -> tuple[np.ndarray, np.ndarray]:
    """Score step over saved units: (return predictions, P(up)) for the
    X_pred the reg/clf units predicted on. Return = saved Ridge meta
    applied to the stacked saved member predictions; P(up) = mean of
    the saved member probabilities — identical to predicting with the
    assembled forecaster on the same rows."""
    d = Path(out_dir)
    meta = joblib.load(d / "meta.joblib")
    cols = [np.load(d / f"regpred_{n}.npz")["pred"] for n in MEMBER_NAMES]
    pred = np.asarray(meta.predict(np.column_stack(cols)), dtype=float)
    prob = np.mean([np.load(d / f"clfprob_{n}.npz")["prob"] for n in MEMBER_NAMES], axis=0)
    return pred, prob


# ---------------------------------------------------------------- assembled forecaster
class _ManualStackingRegressor:
    """predict() twin of sklearn's fitted StackingRegressor with
    passthrough=False: stack the fitted members' predictions (in
    MEMBER_NAMES order) and apply the fitted Ridge meta-learner."""
    def __init__(self, members: list, meta: Ridge):
        self.members = list(members)   # fitted reg members, MEMBER_NAMES order
        self.meta_ = meta              # fitted Ridge

    def predict(self, X):
        X = _X(X)
        cols = [np.asarray(m.predict(X), dtype=float) for m in self.members]
        return self.meta_.predict(np.column_stack(cols))


class ManualStackingForecaster(BaseForecaster):
    """StackingForecaster's interface and numbers, fitted unit by unit.

    ``fit`` runs the whole decomposition in-process (used by the
    verification script and small jobs); the chunked runner instead
    calls the unit functions above and assembles the result with
    ``load_manual_stacking``. Both paths fit the same members with the
    same seeds on the same rows, so both give the same predictions.
    """
    name = StackingForecaster.name

    def __init__(self, seed=42, ridge_alpha: float = RIDGE_ALPHA, member_overrides: dict | None = None):
        super().__init__(seed); self.ridge_alpha = ridge_alpha; self.member_overrides = member_overrides

    def _make_reg(self): return None   # fit() builds _reg directly
    def _make_clf(self): return None   # fit() builds _clf directly

    def fit(self, X, y_ret, y_up):
        X, yr, yu = _X(X), _yr(y_ret), _yu(y_up)
        self.base_rate_ = float(np.mean(yu))
        # Out-of-fold predictions, one fresh member per (member, fold).
        oof = np.zeros((len(X), len(MEMBER_NAMES)))
        for j, name in enumerate(MEMBER_NAMES):
            for train_idx, test_idx in fold_indices(len(X)):
                est = _fresh_member(self.seed, "reg", name, self.member_overrides)
                est.fit(X[train_idx], yr[train_idx])
                oof[test_idx, j] = est.predict(X[test_idx])
        meta = Ridge(alpha=self.ridge_alpha).fit(oof, yr)
        # Final regressor members on the full training data.
        reg_members = []
        for name in MEMBER_NAMES:
            est = _fresh_member(self.seed, "reg", name, self.member_overrides)
            est.fit(X, yr)
            reg_members.append(est)
        self._reg = _ManualStackingRegressor(reg_members, meta)
        # Direction: the project's own soft-voting classifier, fitted
        # exactly as BaseForecaster.fit would fit it.
        self._clf = _SoftVotingClassifier(_tree_members(self.seed, "clf", self.member_overrides))
        self._clf.fit(X, yu)
        return self


def fit_manual_stacking(seed: int, X, y_ret, y_up, ridge_alpha: float = RIDGE_ALPHA,
                        member_overrides: dict | None = None) -> ManualStackingForecaster:
    """Whole-fit helper: fit and return a ManualStackingForecaster.
    Same interface as StackingForecaster(seed).fit(X, y_ret, y_up):
    predict_return(X), predict_up_probability(X), base_rate_."""
    return ManualStackingForecaster(seed, ridge_alpha=ridge_alpha,
                                    member_overrides=member_overrides).fit(X, y_ret, y_up)


def load_manual_stacking(out_dir, seed: int = 42,
                         base_rate: float | None = None) -> ManualStackingForecaster:
    """Assemble a fitted ManualStackingForecaster from the unit outputs
    saved in ``out_dir`` (4 reg joblibs + meta.joblib + 4 clf joblibs).
    ``base_rate`` (= mean of the training y_up) is not part of the unit
    outputs; pass it if the caller knows it."""
    d = Path(out_dir)
    obj = ManualStackingForecaster(seed)
    reg_members = [joblib.load(d / f"reg_{n}.joblib") for n in MEMBER_NAMES]
    meta = joblib.load(d / "meta.joblib")
    obj._reg = _ManualStackingRegressor(reg_members, meta)
    clf_members = [(n, joblib.load(d / f"clf_{n}.joblib")) for n in MEMBER_NAMES]
    obj._clf = _SoftVotingClassifier(clf_members)   # stores members as-is; no refit
    if base_rate is not None:
        obj.base_rate_ = float(base_rate)
    return obj
