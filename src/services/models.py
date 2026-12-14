from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight


class LateFusionClassifier(BaseEstimator, ClassifierMixin):
    """
    Two-branch Late Fusion Classifier for multimodal maintenance data:
      - Structured branch: tree ensemble (RandomForest) on report-time plant metadata
      - Text branch: L2-regularized LogisticRegression on normalized dense embeddings
      - Fusion: CV-tuned probability blend P = alpha * P_text + (1 - alpha) * P_struct
    """

    def __init__(
        self,
        n_struct: int = 8,
        alpha: float | None = None,
        text_C: float = 2.0,
        rf_n_estimators: int = 300,
        rf_max_depth: int = 16,
        rf_min_samples_leaf: int = 2,
        class_weight_multipliers: dict[int, float] | None = None,
        random_state: int = 42,
    ):
        self.n_struct = n_struct
        self.alpha = alpha
        self.text_C = text_C
        self.rf_n_estimators = rf_n_estimators
        self.rf_max_depth = rf_max_depth
        self.rf_min_samples_leaf = rf_min_samples_leaf
        self.class_weight_multipliers = class_weight_multipliers
        self.random_state = random_state

    def _compute_cw(self, y: np.ndarray) -> dict[int, float]:
        classes = np.unique(y)
        weights = compute_class_weight("balanced", classes=classes, y=y)
        cw = {int(c): float(w) for c, w in zip(classes, weights)}
        if self.class_weight_multipliers:
            for k, mult in self.class_weight_multipliers.items():
                if int(k) in cw:
                    cw[int(k)] *= float(mult)
        return cw

    def _make_branches(self, cw: dict[int, float]):
        struct_clf = RandomForestClassifier(
            n_estimators=self.rf_n_estimators,
            max_depth=self.rf_max_depth,
            min_samples_leaf=self.rf_min_samples_leaf,
            class_weight=cw,
            n_jobs=-1,
            random_state=self.random_state,
        )
        text_clf = LogisticRegression(
            C=self.text_C,
            max_iter=2000,
            class_weight=cw,
            random_state=self.random_state,
        )
        return struct_clf, text_clf

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.n_features_in_ = int(X.shape[1])
        self.classes_ = np.unique(y)

        X_s = X[:, : self.n_struct]
        X_t = X[:, self.n_struct :]
        self.text_mean_ = np.mean(X_t, axis=0).astype(np.float32)

        cw = self._compute_cw(y)

        # Tune blend weight alpha via out-of-fold StratifiedKFold if not fixed
        if self.alpha is None:
            min_class_count = int(np.min(np.bincount(y))) if len(y) > 0 else 0
            n_splits = min(5, max(2, min_class_count))
            if n_splits >= 2 and len(y) >= n_splits * len(self.classes_):
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
                oof_s = np.zeros((len(y), len(self.classes_)), dtype=np.float64)
                oof_t = np.zeros((len(y), len(self.classes_)), dtype=np.float64)
                for tr_idx, va_idx in skf.split(X, y):
                    cw_fold = self._compute_cw(y[tr_idx])
                    sc, tc = self._make_branches(cw_fold)
                    sw_tr = sample_weight[tr_idx] if sample_weight is not None else None
                    sc.fit(X_s[tr_idx], y[tr_idx], sample_weight=sw_tr)
                    tc.fit(X_t[tr_idx], y[tr_idx], sample_weight=sw_tr)
                    oof_s[va_idx] = self._align_proba(sc, sc.predict_proba(X_s[va_idx]))
                    oof_t[va_idx] = self._align_proba(tc, tc.predict_proba(X_t[va_idx]))

                best_alpha, best_f1 = 0.55, -1.0
                for a in np.linspace(0.20, 0.85, 14):
                    blend = a * oof_t + (1.0 - a) * oof_s
                    preds = self.classes_[np.argmax(blend, axis=1)]
                    score = float(f1_score(y, preds, average="macro", zero_division=0))
                    if score > best_f1:
                        best_f1 = score
                        best_alpha = float(round(a, 3))
                self.alpha_ = best_alpha
            else:
                self.alpha_ = 0.55
        else:
            self.alpha_ = float(self.alpha)

        self.struct_clf_, self.text_clf_ = self._make_branches(cw)
        self.struct_clf_.fit(X_s, y, sample_weight=sample_weight)
        self.text_clf_.fit(X_t, y, sample_weight=sample_weight)
        return self

    def _align_proba(self, est, proba: np.ndarray) -> np.ndarray:
        if np.array_equal(est.classes_, self.classes_):
            return proba
        out = np.zeros((proba.shape[0], len(self.classes_)), dtype=np.float64)
        idx_map = {c: i for i, c in enumerate(self.classes_)}
        for j, c in enumerate(est.classes_):
            if c in idx_map:
                out[:, idx_map[c]] = proba[:, j]
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        p_s = self._align_proba(self.struct_clf_, self.struct_clf_.predict_proba(X[:, : self.n_struct]))
        p_t = self._align_proba(self.text_clf_, self.text_clf_.predict_proba(X[:, self.n_struct :]))
        return self.alpha_ * p_t + (1.0 - self.alpha_) * p_s

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def predict_branch_probas(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (struct_proba, text_proba) separately — useful for high-precision pseudo-labeling."""
        X = np.asarray(X, dtype=np.float32)
        p_s = self._align_proba(self.struct_clf_, self.struct_clf_.predict_proba(X[:, : self.n_struct]))
        p_t = self._align_proba(self.text_clf_, self.text_clf_.predict_proba(X[:, self.n_struct :]))
        return p_s, p_t


class LateFusionDurationRegressor(BaseEstimator, RegressorMixin):
    """
    Log1p-space Late Fusion Regressor for right-skewed repair durations:
      - Structured branch: GradientBoostingRegressor on report-time metadata
      - Text branch: Ridge regression on dense normalized embeddings
      - Fusion: CV-tuned blend in log1p space, inverted with expm1
    """

    def __init__(
        self,
        n_struct: int = 8,
        alpha: float | None = None,
        ridge_alpha: float = 5.0,
        random_state: int = 42,
    ):
        self.n_struct = n_struct
        self.alpha = alpha
        self.ridge_alpha = ridge_alpha
        self.random_state = random_state

    def _make_branches(self):
        struct_reg = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=self.random_state,
        )
        text_reg = Ridge(alpha=self.ridge_alpha)
        return struct_reg, text_reg

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64)
        y_log = np.log1p(np.clip(y, 0.0, None))
        self.n_features_in_ = int(X.shape[1])

        X_s = X[:, : self.n_struct]
        X_t = X[:, self.n_struct :]

        if self.alpha is None and len(y) >= 20:
            kf = KFold(n_splits=5, shuffle=True, random_state=self.random_state)
            oof_s = np.zeros(len(y), dtype=np.float64)
            oof_t = np.zeros(len(y), dtype=np.float64)
            for tr_idx, va_idx in kf.split(X):
                sr, tr = self._make_branches()
                sr.fit(X_s[tr_idx], y_log[tr_idx])
                tr.fit(X_t[tr_idx], y_log[tr_idx])
                oof_s[va_idx] = sr.predict(X_s[va_idx])
                oof_t[va_idx] = tr.predict(X_t[va_idx])

            best_alpha, best_mae = 0.50, float("inf")
            for a in np.linspace(0.0, 1.0, 21):
                pred_hr = np.expm1(np.clip(a * oof_t + (1.0 - a) * oof_s, 0.0, 6.0))
                mae = float(mean_absolute_error(y, pred_hr))
                if mae < best_mae:
                    best_mae = mae
                    best_alpha = float(round(a, 3))
            self.alpha_ = best_alpha
        else:
            self.alpha_ = float(self.alpha if self.alpha is not None else 0.50)

        self.struct_reg_, self.text_reg_ = self._make_branches()
        self.struct_reg_.fit(X_s, y_log)
        self.text_reg_.fit(X_t, y_log)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        p_s = self.struct_reg_.predict(X[:, : self.n_struct])
        p_t = self.text_reg_.predict(X[:, self.n_struct :])
        pred_log = self.alpha_ * p_t + (1.0 - self.alpha_) * p_s
        return np.clip(np.expm1(np.clip(pred_log, 0.0, 6.0)), 0.05, None)
