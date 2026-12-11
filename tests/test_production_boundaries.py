import numpy as np
import pandas as pd
import pytest
from src.generate_data import build_dataset, create_production_data

@pytest.mark.parametrize("value", [np.nan, np.inf, "bad", 1+2j])
def test_shifted_features_require_finite_real_values(value):
    frame = build_dataset(20)
    frame["usage_hours"] = value
    with pytest.raises(ValueError, match="finite and real"):
        create_production_data(frame, n_samples=5)
