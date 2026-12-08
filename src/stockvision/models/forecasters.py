"""Forecasters — one clean OOP interface for the models that earned their place.

Every model in this file survived a 32-model benchmark (20 regressors +
12 classifiers, plus an LSTM) run under one leakage-free protocol — see
reports/MODEL_ZOO_REPORT.md. The rest were removed so this codebase stays
small and easy to read. What remains:

  Persistence    the mandatory no-change baseline (predicts return 0).
                 Not a competitor — the yardstick every skill score uses.
  RandomForest   PRODUCTION WINNER of the main pipeline (with x0.25 shrinkage).
  LightGBM       best direction classifier on validation (balanced acc 52.3%).
  XGBoost        strong, diverse ensemble member (Stacking + walk-forward).
  Stacking       best regressor of the whole zoo on validation: RF + XGBoost +
                 LightGBM + ExtraTrees members with a Ridge meta-learner
                 that LEARNS each member's weight from out-of-fold predictions.
  SeedEnsemble   Cycle 3 wrapper: every stochastic candidate is trained
                 under 3 seeds and its predictions averaged, so selection
                 and the final model carry no single-seed luck.

Each forecaster predicts (a) next-session log return (regression) and
(b) P(up) (classification), through the same BaseForecaster interface.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              RandomForestClassifier, RandomForestRegressor,
                              StackingRegressor)
from sklearn.linear_model import Ridge


class BaseForecaster(ABC):
    name: str = "base"
    def __init__(self, seed: int = 42): self.seed = seed; self._reg = None; self._clf = None; self.base_rate_ = 0.5
    @abstractmethod
    def _make_reg(self): ...
    @abstractmethod
    def _make_clf(self): ...
    def fit(self, X, y_ret, y_up):
        self.base_rate_ = float(np.mean(y_up))
        self._reg = self._make_reg(); self._reg.fit(X, y_ret)
        self._clf = self._make_clf(); self._clf.fit(X, y_up)
        return self
    def predict_return(self, X): return np.asarray(self._reg.predict(X), dtype=float)
    def predict_up_probability(self, X):
        if hasattr(self._clf, "predict_proba"):
            p = self._clf.predict_proba(X); classes = list(self._clf.classes_)
            return p[:, classes.index(1)] if 1 in classes else np.full(len(X), self.base_rate_)
        return np.full(len(X), self.base_rate_)


class PersistenceForecaster(BaseForecaster):
    name = "Persistence (baseline)"
    def _make_reg(self): return _ZeroRegressor()
    def _make_clf(self): return _BaseRateClassifier()
    def fit(self, X, y_ret, y_up):
        self.base_rate_ = float(np.mean(y_up)); self._reg = _ZeroRegressor().fit(X, y_ret); self._clf = _BaseRateClassifier(self.base_rate_).fit(X, y_up); return self

class _ZeroRegressor:
    def fit(self, X, y): return self
    def predict(self, X): return np.zeros(len(X))
class _BaseRateClassifier:
    def __init__(self, rate=0.5): self.rate = rate; self.classes_ = np.array([0, 1])
    def fit(self, X, y): return self
    def predict_proba(self, X): return np.column_stack([np.full(len(X), 1 - self.rate), np.full(len(X), self.rate)])


class RandomForestForecaster(BaseForecaster):
    name = "Random Forest"
    def __init__(self, seed=42, **kw): super().__init__(seed); self.kw = kw
    def _make_reg(self):
        params = dict(n_estimators=400, max_depth=10, min_samples_leaf=10, n_jobs=-1, random_state=self.seed)
        params.update(self.kw)  # kw OVERRIDES defaults (explicit duplicate kwargs would raise TypeError)
        return RandomForestRegressor(**params)
    def _make_clf(self): return RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=10, n_jobs=-1, random_state=self.seed)

class XGBoostForecaster(BaseForecaster):
    name = "XGBoost"
    def __init__(self, seed=42, **kw): super().__init__(seed); self.kw = kw
    def _make_reg(self):
        from xgboost import XGBRegressor
        params = dict(n_estimators=500, max_depth=3, learning_rate=0.03, subsample=0.8,
                      colsample_bytree=0.8, reg_lambda=5.0, random_state=self.seed, n_jobs=-1)
        params.update(self.kw)
        return XGBRegressor(**params)
    def _make_clf(self):
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.03, subsample=0.8,
                             colsample_bytree=0.8, reg_lambda=5.0, random_state=self.seed, n_jobs=-1, eval_metric="logloss")

class LightGBMForecaster(BaseForecaster):
    name = "LightGBM"
    def __init__(self, seed=42, **kw): super().__init__(seed); self.kw = kw
    def _make_reg(self):
        from lightgbm import LGBMRegressor
        params = dict(n_estimators=500, num_leaves=31, learning_rate=0.03, subsample=0.8,
                      colsample_bytree=0.8, reg_lambda=5.0, random_state=self.seed, n_jobs=-1, verbose=-1)
        params.update(self.kw)
        return LGBMRegressor(**params)
    def _make_clf(self):
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=500, num_leaves=31, learning_rate=0.03, subsample=0.8,
                              colsample_bytree=0.8, reg_lambda=5.0, random_state=self.seed, n_jobs=-1, verbose=-1)


def _tree_members(seed: int, kind: str, overrides: dict | None = None) -> list:
    """The four diverse tree models used inside the Stacking ensemble.
    Same hyperparameters as the standalone forecasters, for consistency.
    ``overrides`` (Cycle 4 fine-tuning) maps a member name to sklearn
    params applied via set_params — e.g. {"xgb": {"max_depth": 2}} —
    so a tuned member can be built without touching the defaults."""
    from xgboost import XGBClassifier, XGBRegressor
    from lightgbm import LGBMClassifier, LGBMRegressor
    if kind == "reg":
        members = [("rf", RandomForestRegressor(n_estimators=400, max_depth=10, min_samples_leaf=10, n_jobs=-1, random_state=seed)),
                ("xgb", XGBRegressor(n_estimators=500, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, random_state=seed)),
                ("lgbm", LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, verbose=-1, random_state=seed)),
                ("et", ExtraTreesRegressor(n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=seed))]
    else:
        members = [("rf", RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=10, n_jobs=-1, random_state=seed)),
            ("xgb", XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, random_state=seed, eval_metric="logloss")),
            ("lgbm", LGBMClassifier(n_estimators=500, num_leaves=31, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, verbose=-1, random_state=seed)),
            ("et", ExtraTreesClassifier(n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=seed))]
    if overrides:
        out = []
        for name, est in members:
            if name in overrides:
                est.set_params(**overrides[name])
            out.append((name, est))
        return out
    return members


class CatBoostForecaster(BaseForecaster):
    """CatBoost gradient boosting — re-added as a Stage 4 candidate.

    It was tested in the Round-2 zoo (validation MAE 0.01323, test skill
    -1.58%) and pruned with the rest of the zoo; the expansion re-runs it
    under the current protocol beside the other candidates.
    """
    name = "CatBoost"
    def __init__(self, seed=42, **kw): super().__init__(seed); self.kw = kw
    def _make_reg(self):
        from catboost import CatBoostRegressor
        params = dict(iterations=1000, depth=6, learning_rate=0.03,
                      random_seed=self.seed, verbose=0)
        params.update(self.kw)
        return CatBoostRegressor(**params)
    def _make_clf(self):
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=1000, depth=6, learning_rate=0.03,
                                  random_seed=self.seed, verbose=0)


class _SoftVotingClassifier:
    """Averages P(up) across member classifiers (used for Stacking's direction)."""
    def __init__(self, members): self.members = [m for _, m in members]; self.classes_ = np.array([0, 1])
    def fit(self, X, y):
        for m in self.members: m.fit(X, y)
        return self
    def predict_proba(self, X):
        ps = []
        for m in self.members:
            p = m.predict_proba(X); cls = list(m.classes_)
            ps.append(p[:, cls.index(1)] if 1 in cls else np.full(len(X), 0.5))
        up = np.mean(ps, axis=0)
        return np.column_stack([1 - up, up])


class StackingForecaster(BaseForecaster):
    """Best regressor of the model zoo on validation (MAE 0.01320).

    Returns: StackingRegressor — the four tree members make out-of-fold
    predictions and a Ridge meta-learner learns how to combine them.
    Direction: soft vote of the same four members as classifiers.
    """
    name = "Stacking (RF+XGB+LGBM+ET, Ridge meta)"
    def __init__(self, seed=42, ridge_alpha: float = 10.0, member_overrides: dict | None = None):
        super().__init__(seed); self.ridge_alpha = ridge_alpha; self.member_overrides = member_overrides
    def _make_reg(self):
        return StackingRegressor(_tree_members(self.seed, "reg", self.member_overrides),
                                 final_estimator=Ridge(alpha=self.ridge_alpha), cv=3, passthrough=False)
    def _make_clf(self): return _SoftVotingClassifier(_tree_members(self.seed, "clf", self.member_overrides))


class ShrunkForecaster(BaseForecaster):
    """Wraps a forecaster and scales its return predictions by `factor` (<1).

    Rationale (documented, validation-tuned only): daily returns are mostly
    noise, so raw ML predictions are over-dispersed. Shrinking toward the
    no-change forecast of 0 reduces out-of-sample MAE/RMSE when signal is weak.
    The factor is chosen on validation, never on test. This wrapper is what
    turned Random Forest into the production winner (x0.25).
    """
    def __init__(self, base: BaseForecaster, factor: float):
        super().__init__(base.seed); self.base, self.factor = base, factor
        self.name = f"{base.name} x{factor}"
    def _make_reg(self): return None
    def _make_clf(self): return None
    def fit(self, X, y_ret, y_up): self.base.fit(X, y_ret, y_up); self.base_rate_ = self.base.base_rate_; return self
    def predict_return(self, X): return self.factor * self.base.predict_return(X)
    def predict_up_probability(self, X): return self.base.predict_up_probability(X)


class SeedEnsembleForecaster(BaseForecaster):
    """Averages one forecaster family over several random seeds (Cycle 3).

    Rationale: a single seed's validation score contains seed luck — the
    same family re-trained with another seed scores slightly differently,
    and picking the luckiest seed would be fitting noise. Training the
    SAME class with identical hyperparameters under SEEDS and averaging
    the predictions removes that luck from both model selection and the
    final model, instead of shopping for the best seed. Per-seed scores
    are still recorded (member_predict_return) so the pipeline can report
    how large the seed effect was — diagnosis without selection on it.
    """
    def __init__(self, factory, seeds=(42, 123, 456), label: str | None = None):
        super().__init__(seeds[0])
        self.factory = factory            # callable(seed) -> BaseForecaster
        self.seeds = tuple(seeds)
        self.members: list[BaseForecaster] = []
        self.name = f"{label or factory(seeds[0]).name} [seed-ensemble x{len(self.seeds)}]"
    def _make_reg(self): return None
    def _make_clf(self): return None
    def fit(self, X, y_ret, y_up):
        self.members = [self.factory(s).fit(X, y_ret, y_up) for s in self.seeds]
        self.base_rate_ = float(np.mean([m.base_rate_ for m in self.members]))
        return self
    def predict_return(self, X):
        return np.mean([m.predict_return(X) for m in self.members], axis=0)
    def predict_up_probability(self, X):
        return np.mean([m.predict_up_probability(X) for m in self.members], axis=0)
    def member_predict_return(self, X):
        """Per-seed return predictions, in self.seeds order (robustness report)."""
        return [m.predict_return(X) for m in self.members]


# ---- Module-level seed factories ----
# SeedEnsembleForecaster stores its factory, and a fitted winner is saved
# with joblib — so the factory must be a module-level function that pickle
# can reference by name. A lambda cannot be pickled; that is exactly why
# the Cycle 3 winner's model dump failed and left a corrupt stub. Always
# build seed-ensembles with these factories, never with a lambda.
def make_random_forest(seed: int) -> BaseForecaster:
    return RandomForestForecaster(seed)


def make_xgboost(seed: int) -> BaseForecaster:
    return XGBoostForecaster(seed)


def make_lightgbm(seed: int) -> BaseForecaster:
    return LightGBMForecaster(seed)


def make_catboost(seed: int) -> BaseForecaster:
    return CatBoostForecaster(seed)


def make_stacking_forecaster(seed: int) -> BaseForecaster:
    """A single StackingForecaster. (make_stacking below returns the
    pipeline's candidate LIST instead — the names differ on purpose.)"""
    return StackingForecaster(seed)


def make_stacking(seed: int) -> BaseForecaster:
    return StackingForecaster(seed)


def all_forecasters(seed: int = 42) -> list[BaseForecaster]:
    """The pruned production candidate list. The pipeline additionally tests
    StackingForecaster as a challenger (it is slower to fit) and shrinkage
    variants of the winner — see pipeline/train_pipeline.py."""
    return [PersistenceForecaster(seed), RandomForestForecaster(seed),
            XGBoostForecaster(seed), LightGBMForecaster(seed)]
