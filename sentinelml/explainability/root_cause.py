from numbers import Integral
from collections.abc import Mapping, Set

import numpy as np
from typing import List, Dict, Any

class RootCauseExplainer:
    """Ranks shifts in mean absolute attribution, not established causal effects."""
    
    def __init__(self, feature_names: List[str]):
        if isinstance(feature_names, (str, bytes, Mapping, Set)) or np.ma.is_masked(feature_names):
            raise ValueError("feature_names must be a nonempty sequence of unique nonempty strings")
        try:
            names = list(feature_names)
        except TypeError as exc:
            raise ValueError("feature_names must be a nonempty sequence of unique nonempty strings") from exc
        if (not names or any(not isinstance(name, str) or not name.strip() for name in names)
                or len(set(names)) != len(names)):
            raise ValueError("feature_names must be a nonempty sequence of unique nonempty strings")
        self.feature_names = names

    def rank_contributing_features(
        self, 
        baseline_shap_values: np.ndarray, 
        degraded_shap_values: np.ndarray, 
        top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Calculates changes in mean absolute SHAP attribution per feature.
        This is a descriptive ranking, not proof that a feature caused a failure.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        def real_matrix(values):
            try:
                if np.ma.is_masked(values):
                    raise ValueError("Masked SHAP values are unsupported")
                if isinstance(values, (tuple, list)) and any(
                    isinstance(item, (bool, np.bool_)) for item in np.asarray(values, dtype=object).flat
                ):
                    raise ValueError("Boolean SHAP values are unsupported")
                matrix = np.asarray(values)
                if matrix.dtype.kind not in "iuf":
                    raise ValueError("SHAP attributions must contain real numeric values")
                return matrix.astype(float, copy=False)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("SHAP attributions must contain real numeric values") from exc

        baseline_shap_values = real_matrix(baseline_shap_values)
        degraded_shap_values = real_matrix(degraded_shap_values)
        for values in (baseline_shap_values, degraded_shap_values):
            if (values.ndim != 2 or values.shape[0] == 0
                    or values.shape[1] != len(self.feature_names)
                    or not np.isfinite(values).all()):
                raise ValueError("SHAP attributions must be finite nonempty observation-by-feature matrices")
        def mean_abs(values):
            absolute = np.abs(values)
            scale = np.max(absolute, axis=0)
            normalized = np.divide(absolute, scale, out=np.zeros_like(absolute), where=scale != 0)
            return np.mean(normalized, axis=0) * scale

        baseline_mean_abs = mean_abs(baseline_shap_values)
        degraded_mean_abs = mean_abs(degraded_shap_values)
        
        shift_magnitudes = np.abs(degraded_mean_abs - baseline_mean_abs)
        # Stable descending order resolves equal shifts by declared feature position.
        top_indices = np.argsort(-shift_magnitudes, kind="stable")[:top_k]
        
        ranked_causes = []
        for rank, idx in enumerate(top_indices, start=1):
            ranked_causes.append({
                "rank": rank,
                "feature": self.feature_names[idx] if idx < len(self.feature_names) else f"feature_{idx}",
                "shift_magnitude": float(shift_magnitudes[idx]),
                "baseline_importance": float(baseline_mean_abs[idx]),
                "degraded_importance": float(degraded_mean_abs[idx])
            })
            
        return ranked_causes

