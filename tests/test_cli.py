import pytest

from driftguard.cli import main


def test_cli_check_no_drift_between_identical_files(tmp_path, capsys):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("a,b\n" + "\n".join(f"{i},{i * 2}" for i in range(50)))

    main(["check", str(csv_path), str(csv_path)])

    captured = capsys.readouterr()
    assert "no drift detected" in captured.out


def test_cli_check_exits_nonzero_on_drift(tmp_path):
    reference = tmp_path / "reference.csv"
    current = tmp_path / "current.csv"
    reference.write_text("a\n" + "\n".join(str(i) for i in range(200)))
    current.write_text("a\n" + "\n".join(str(i + 1000) for i in range(200)))

    with pytest.raises(SystemExit) as exc_info:
        main(["check", str(reference), str(current)])
    assert exc_info.value.code == 1


def test_cli_demo_runs_end_to_end(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["demo", "--n", "300"])
    captured = capsys.readouterr()
    assert "Overall:" in captured.out
    assert exc_info.value.code == 1
