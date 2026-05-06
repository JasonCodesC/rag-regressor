from pathlib import Path

from fastapi.testclient import TestClient

from ragguard.api import app


def test_api_health_and_run_flow(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from ragguard.pipeline.artifacts import copy_starter_project

    copy_starter_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"
    created = client.post(
        "/runs", json={"config_path": "configs/baseline.yaml", "name": "api"}
    ).json()
    run_id = created["run_id"]

    assert created["status"] == "succeeded"
    assert client.get(f"/runs/{run_id}").status_code == 200
    assert client.get(f"/runs/{run_id}/examples").status_code == 200
    assert client.get(f"/runs/{run_id}/metrics").status_code == 200
