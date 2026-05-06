from pathlib import Path

from typer.testing import CliRunner

from ragguard.cli import app


def test_cli_demo_flow(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    runner = CliRunner()
    demo = tmp_path / "demo"
    result = runner.invoke(app, ["init", "--target", str(demo)])
    assert result.exit_code == 0, result.output

    monkeypatch.chdir(demo)
    baseline = runner.invoke(app, ["run", "--config", "configs/baseline.yaml"])
    experiment = runner.invoke(app, ["run", "--config", "configs/experiment.yaml"])
    listing = runner.invoke(app, ["list-runs"])
    compare = runner.invoke(app, ["compare", "--base", "baseline", "--candidate", "experiment"])
    report = runner.invoke(app, ["report", "--run", "baseline", "--out", "reports/baseline.html"])

    assert baseline.exit_code == 0, baseline.output
    assert experiment.exit_code == 0, experiment.output
    assert listing.exit_code == 0, listing.output
    assert compare.exit_code == 0, compare.output
    assert report.exit_code == 0, report.output
    assert Path("reports/baseline.html").exists()
