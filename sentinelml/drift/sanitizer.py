from numbers import Real

import numpy as np
from typing import Tuple

class DataSanitizer:
    """Pre-cleans and validates numeric feature distributions before drift computation."""
    
    @staticmethod
    def sanitize_arrays(baseline: np.ndarray, current: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Removes NaN and infinite values, ensuring non-empty clean arrays."""
        try:
            baseline, current = np.asanyarray(baseline), np.asanyarray(current)
            if baseline.ndim != 1 or current.ndim != 1:
                raise ValueError("Distributions must be one-dimensional numeric samples")
            if np.iscomplexobj(baseline) or np.iscomplexobj(current):
                raise ValueError("Distributions must contain real-valued samples")
            # A masked observation is missing even if its underlying storage
            # still contains a finite number or an outlier.
            if np.ma.isMaskedArray(baseline):
                baseline = baseline.compressed()
            if np.ma.isMaskedArray(current):
                current = current.compressed()
            baseline = baseline.astype(float, copy=False)
            current = current.astype(float, copy=False)
        except (TypeError, OverflowError) as exc:
            raise ValueError("Distributions must contain representable real numeric samples") from exc
        clean_base = baseline[np.isfinite(baseline)]
        clean_curr = current[np.isfinite(current)]
        
        if len(clean_base) == 0 or len(clean_curr) == 0:
            raise ValueError("Distribution contains no valid finite samples.")
            
        return clean_base, clean_curr

    @staticmethod
    def is_constant_feature(data: np.ndarray, tolerance: float = 1e-8) -> bool:
        """Flag low-variance finite samples using an absolute standard-deviation tolerance."""
        if (isinstance(tolerance, bool) or not isinstance(tolerance, Real)
                or not np.isfinite(tolerance) or tolerance < 0):
            raise ValueError("tolerance must be a finite nonnegative number")
        clean, _ = DataSanitizer.sanitize_arrays(data, data)
        scale = np.max(np.abs(clean))
        if scale == 0:
            return True
        normalized_std = np.std(clean / scale)
        if normalized_std == 0:
            return True
        return bool(normalized_std * scale < tolerance)

