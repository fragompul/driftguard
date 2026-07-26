import pytest

from driftguard.io import load_features_csv


def test_load_features_csv_parses_numeric_columns(tmp_path):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("a,b\n1,2.5\n3,4.5\n")

    data = load_features_csv(csv_path)

    assert data == {"a": [1.0, 3.0], "b": [2.5, 4.5]}


def test_load_features_csv_raises_on_non_numeric_value(tmp_path):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("a,b\n1,not_a_number\n")

    with pytest.raises(ValueError):
        load_features_csv(csv_path)
