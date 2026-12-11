from types import SimpleNamespace
import pytest
from src.model_contracts import model_feature_order


@pytest.mark.parametrize("expected", [[], ["x", "x"], [""], [1]])
def test_ambiguous_expected_schema_is_rejected_even_without_model_names(expected):
    with pytest.raises(ValueError, match="Expected feature schema"):
        model_feature_order(SimpleNamespace(), expected)
