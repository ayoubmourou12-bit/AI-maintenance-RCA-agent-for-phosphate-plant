from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import shap

from src.services.features import STRUCT_FEATURE_LABELS, build_feature_vector
from src.services.loader import ArtifactBundle


def _extract_class_shap(shap_vals: Any, pred_idx: int) -> np.ndarray:
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[pred_idx])[0]
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        return arr[0, :, pred_idx]
    if arr.ndim == 2:
        return arr[0]
    return arr.flatten()


def get_shap_values(
    bundle: ArtifactBundle,
    description: str,
    equipment: str = "",
    equipment_type: str = "",
    area: str = "",
    department: str = "",
    timestamp: datetime | None = None,
    q_vec: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Explain Level 1 Cause Family (`clf_family`):
      - For LateFusionClassifier: runs fast cached TreeExplainer on the 8-feature structured RF
        branch (<2ms) + exact analytical linear attribution on the 384-dim text LogisticRegression branch.
      - For plain RandomForestClassifier (fallback/tests): runs cached TreeExplainer on full vector.
    """
    clf = bundle.clf_family
    n_struct = bundle.n_struct_for(clf)
    x = build_feature_vector(
        bundle,
        description,
        equipment=equipment,
        equipment_type=equipment_type,
        area=area,
        department=department,
        n_struct=n_struct,
        timestamp=timestamp,
        q_vec=q_vec,
    )

    pred_class = int(clf.predict(x)[0])
    if hasattr(clf, "classes_"):
        matches = np.where(clf.classes_ == pred_class)[0]
        pred_idx = int(matches[0]) if len(matches) > 0 else 0
    else:
        pred_idx = pred_class

    struct_names = STRUCT_FEATURE_LABELS[:n_struct]

    # Fast Hybrid SHAP path for LateFusionClassifier
    if hasattr(clf, "struct_clf_") and hasattr(clf, "text_clf_"):
        if bundle.shap_explainer is None:
            bundle.shap_explainer = shap.TreeExplainer(clf.struct_clf_)

        sv = bundle.shap_explainer.shap_values(x[:, :n_struct])
        s_vals = _extract_class_shap(sv, pred_idx)

        alpha = float(getattr(clf, "alpha_", 0.5))
        struct_shaps = [round(float((1.0 - alpha) * v), 5) for v in s_vals[:n_struct]]

        text_mean = getattr(clf, "text_mean_", np.zeros(x.shape[1] - n_struct, dtype=np.float32))
        text_delta = x[0, n_struct:] - text_mean
        coef = clf.text_clf_.coef_[pred_idx] if clf.text_clf_.coef_.ndim == 2 else clf.text_clf_.coef_
        # Scale log-odds contribution by 0.25 (max sigmoid derivative) to match probability-space TreeSHAP
        text_shap = round(float(alpha * np.dot(coef, text_delta) * 0.25), 5)

        return {
            "model": "clf_family (Level 1 Late Fusion)",
            "predicted_class": str(bundle.le_family.inverse_transform([pred_class])[0]),
            "feature_names": struct_names + ["Description Text (NLP)"],
            "shap_values": struct_shaps + [text_shap],
        }

    # Standard fallback for plain tree classifiers
    if bundle.shap_explainer is None:
        bundle.shap_explainer = shap.TreeExplainer(clf)

    shap_vals = bundle.shap_explainer.shap_values(x)
    vals = _extract_class_shap(shap_vals, pred_idx)

    struct_shaps = [round(float(v), 5) for v in vals[:n_struct]]
    text_shap = round(float(np.sum(vals[n_struct:])), 5)

    return {
        "model": "clf_family (Level 1)",
        "predicted_class": str(bundle.le_family.inverse_transform([pred_class])[0]),
        "feature_names": struct_names + ["Description Text (NLP)"],
        "shap_values": struct_shaps + [text_shap],
    }
