import pytest
from pydantic import ValidationError
from api.main import PredictionRequest


@pytest.mark.parametrize("value", [True, False, "12.5"])
def test_customer_features_require_json_numbers(value):
    payload = dict.fromkeys(PredictionRequest.model_fields, 1)
    payload["tenure"] = value
    with pytest.raises(ValidationError):
        PredictionRequest(**payload)


def test_integer_measurements_remain_valid():
    assert PredictionRequest(**dict.fromkeys(PredictionRequest.model_fields, 1)).tenure == 1
