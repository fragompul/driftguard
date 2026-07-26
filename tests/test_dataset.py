from driftguard.dataset import generate_credit_dataset, simulate_model_scores


def test_generate_credit_dataset_shapes_and_ranges():
    features, labels = generate_credit_dataset(200, seed=1, drift=False)

    assert set(features) == {"age", "income", "credit_utilization", "num_late_payments"}
    assert all(len(v) == 200 for v in features.values())
    assert len(labels) == 200
    assert all(label in (0, 1) for label in labels)
    assert all(0.0 <= u <= 1.0 for u in features["credit_utilization"])


def test_generate_credit_dataset_is_deterministic_for_same_seed():
    features1, labels1 = generate_credit_dataset(100, seed=7, drift=False)
    features2, labels2 = generate_credit_dataset(100, seed=7, drift=False)
    assert features1 == features2
    assert labels1 == labels2


def test_generate_credit_dataset_drift_shifts_income_lower():
    reference, _ = generate_credit_dataset(2000, seed=1, drift=False)
    current, _ = generate_credit_dataset(2000, seed=1, drift=True)

    ref_mean_income = sum(reference["income"]) / len(reference["income"])
    cur_mean_income = sum(current["income"]) / len(current["income"])

    assert cur_mean_income < ref_mean_income


def test_generate_credit_dataset_drift_raises_default_rate():
    reference, ref_labels = generate_credit_dataset(3000, seed=1, drift=False)
    current, cur_labels = generate_credit_dataset(3000, seed=1, drift=True)

    ref_rate = sum(ref_labels) / len(ref_labels)
    cur_rate = sum(cur_labels) / len(cur_labels)

    assert cur_rate > ref_rate


def test_simulate_model_scores_returns_bounded_probabilities():
    features, _ = generate_credit_dataset(300, seed=1)
    scores = simulate_model_scores(features)
    assert len(scores) == 300
    assert all(0.0 <= s <= 1.0 for s in scores)
