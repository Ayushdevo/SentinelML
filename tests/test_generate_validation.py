"""Python bools are integers, but not valid dataset sizes."""
import pytest

from src.generate_data import build_dataset


@pytest.mark.parametrize("bad_size", [True, False, 0, 9, 1.5, "100"])
def test_invalid_sample_sizes_fail_explicitly(bad_size):
    with pytest.raises(ValueError, match="n_samples"):
        build_dataset(bad_size)


def test_seed_controls_reference_reproducibility():
    from pandas.testing import assert_frame_equal
    assert_frame_equal(build_dataset(30, seed=12), build_dataset(30, seed=12))
    assert not build_dataset(30, seed=12).equals(build_dataset(30, seed=13))


@pytest.mark.parametrize("bad", [True, -1, 2**32, 1.5])
def test_invalid_seed_is_reported_at_api_boundary(bad):
    with pytest.raises(ValueError, match="seed"):
        build_dataset(30, seed=bad)


def test_production_size_and_seed_are_respected():
    from pandas.testing import assert_frame_equal
    from src.generate_data import create_production_data
    reference = build_dataset(30)
    original = reference.copy()
    first = create_production_data(reference, n_samples=12, seed=8)
    assert len(first) == 12
    assert_frame_equal(first, create_production_data(reference, n_samples=12, seed=8))
    assert not first.equals(create_production_data(reference, n_samples=12, seed=9))
    assert_frame_equal(reference, original)


@pytest.mark.parametrize("bad", [True, -1, 0, 1.5])
def test_rejects_invalid_production_sizes(bad):
    from src.generate_data import create_production_data
    with pytest.raises(ValueError, match="production n_samples"):
        create_production_data(build_dataset(30), n_samples=bad)


def test_small_demo_writes_both_requested_partitions(tmp_path):
    import pandas as pd
    from src.generate_data import main
    main(["--output-dir", str(tmp_path), "--population", "30", "--reference-size", "20", "--production-size", "5"])
    reference = pd.read_csv(tmp_path / "reference.csv")
    production = pd.read_csv(tmp_path / "production.csv")
    assert (len(reference), len(production)) == (20, 5)
    assert list(reference.columns) == list(production.columns)


def test_cli_refuses_an_empty_production_source(tmp_path):
    from src.generate_data import main
    with pytest.raises(SystemExit) as exc:
        main(["--output-dir", str(tmp_path), "--population", "30", "--reference-size", "30"])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_nullable_integer_features_accept_fractional_production_shifts():
    from src.generate_data import create_production_data

    reference = build_dataset(30)
    reference["monthly_charges"] = reference["monthly_charges"].round().astype("Int64")
    result = create_production_data(reference, n_samples=10)
    assert result["monthly_charges"].dtype.kind == "f"
    assert (result["monthly_charges"] % 1 != 0).any()
    assert str(reference["monthly_charges"].dtype) == "Int64"


def test_boolean_features_do_not_get_treated_as_customer_counts():
    from src.generate_data import create_production_data

    reference = build_dataset(30)
    reference["support_calls"] = True
    with pytest.raises(ValueError, match="support_calls.*numeric"):
        create_production_data(reference)
