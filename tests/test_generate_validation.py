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
