import random

import pytest

from driftguard.stats import ks_2sample, population_stability_index


def test_ks_2sample_identical_distributions_have_high_p_value():
    rng = random.Random(0)
    sample = [rng.gauss(0, 1) for _ in range(500)]
    sample2 = [rng.gauss(0, 1) for _ in range(500)]

    result = ks_2sample(sample, sample2)

    assert result.p_value > 0.05
    assert 0.0 <= result.statistic <= 1.0


def test_ks_2sample_shifted_distributions_have_low_p_value():
    rng = random.Random(0)
    sample1 = [rng.gauss(0, 1) for _ in range(500)]
    sample2 = [rng.gauss(5, 1) for _ in range(500)]

    result = ks_2sample(sample1, sample2)

    assert result.p_value < 0.01
    assert result.statistic > 0.5


def test_ks_2sample_identical_samples_have_zero_statistic():
    sample = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = ks_2sample(sample, list(sample))
    assert result.statistic == 0.0
    assert result.p_value == pytest.approx(1.0, abs=1e-6)


def test_ks_2sample_constant_samples():
    sample1 = [5.0] * 50
    sample2 = [5.0] * 50
    result = ks_2sample(sample1, sample2)
    assert result.statistic == 0.0
    assert result.p_value == pytest.approx(1.0, abs=1e-6)


def test_ks_2sample_rejects_empty_samples():
    with pytest.raises(ValueError, match="non-empty samples"):
        ks_2sample([], [1.0, 2.0])
    with pytest.raises(ValueError, match="non-empty samples"):
        ks_2sample([1.0], [])


def test_psi_is_near_zero_for_identical_distributions():
    rng = random.Random(1)
    sample = [rng.gauss(0, 1) for _ in range(1000)]
    sample2 = [rng.gauss(0, 1) for _ in range(1000)]

    psi = population_stability_index(sample, sample2, bins=10)

    assert psi < 0.1


def test_psi_is_large_for_shifted_distributions():
    rng = random.Random(1)
    sample1 = [rng.gauss(0, 1) for _ in range(1000)]
    sample2 = [rng.gauss(3, 1) for _ in range(1000)]

    psi = population_stability_index(sample1, sample2, bins=10)

    assert psi > 0.25


def test_psi_rejects_empty_samples():
    with pytest.raises(ValueError, match="non-empty samples"):
        population_stability_index([], [1.0])
    with pytest.raises(ValueError, match="non-empty samples"):
        population_stability_index([1.0], [])


def test_psi_constant_samples():
    sample1 = [10.0] * 100
    sample2 = [10.0] * 100
    psi = population_stability_index(sample1, sample2, bins=5)
    assert psi == pytest.approx(0.0, abs=1e-4)
