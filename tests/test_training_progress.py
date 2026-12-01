import asyncio
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from backend.core.models import utc_now_ms
from backend.evolution.sequence_net import SequenceConvNet
from test_paper_cohorts import setup


def report_from_worker(*, progress):
    progress({"stage": "dl_training", "epoch": 1, "epochs": 2, "batch": 1, "batches": 4})
    time.sleep(.5)
    progress({"stage": "training_ml", "samples": 80})
    return 42


@pytest.mark.parametrize("process_worker", [False, True])
@pytest.mark.asyncio
async def test_progress_arrives_before_compute_finishes_without_blocking_api(tmp_path, process_worker):
    from httpx import ASGITransport, AsyncClient
    from backend.api.routes import create_app
    orch, db = setup(tmp_path)
    orch.env.control_api_token = "c"*32
    orch.evolution_running = True
    orch.training_phase = "training_and_validation"
    orch.training_info = {"status": "running", "kind": "Training Ground", "window_bars": 20160,
        "dry_run": False, "started_at_ms": utc_now_ms()}
    executor = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) if process_worker else None
    orch.training_executor = executor
    await db.connect()
    task = asyncio.create_task(orch._training_compute(report_from_worker, report_progress=True))
    try:
        async with AsyncClient(transport=ASGITransport(app=create_app(orch)), base_url="http://test",
                               headers={"X-Control-Token": "c"*32}) as client:
            deadline = asyncio.get_running_loop().time()+10
            while "progress" not in orch.training_info:
                assert asyncio.get_running_loop().time()<deadline
                await asyncio.sleep(.01)
            assert not task.done()
            response = await asyncio.wait_for(client.get("/api/research"), timeout=2)
            progress = response.json()["training"]["progress"]
            assert progress["stage"] == "dl_training"
            assert (progress["epoch"], progress["batches"]) == (1, 4)
            assert (await client.get("/api/health")).status_code == 200
            assert await task == 42
            assert orch.training_info["progress"]["stage"] == "training_ml"
    finally:
        await asyncio.gather(task, return_exceptions=True)
        if executor:
            executor.shutdown(wait=True, cancel_futures=True)
        await db.close()


def test_dl_progress_does_not_change_training_results():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(64, 32, 8))
    yd = rng.integers(0, 3, 64)
    yv = rng.integers(0, 2, 64)
    baseline, instrumented = SequenceConvNet(seed=42), SequenceConvNet(seed=42)
    events = []
    expected = baseline.fit(x, yd, yv, epochs=2)
    actual = instrumented.fit(x, yd, yv, epochs=2, progress=events.append)
    assert actual == expected
    assert all(np.array_equal(baseline.params[key], instrumented.params[key]) for key in baseline.params)
    assert {e["stage"] for e in events} == {"dl_training", "dl_validation"}
    assert events[-1]["epoch"] == 2


@pytest.mark.asyncio
async def test_training_failure_clears_running_and_records_terminal_status(tmp_path, monkeypatch):
    orch, db = setup(tmp_path)
    async def fail(*args, **kwargs):
        raise RuntimeError("worker failed")
    async def bars(*args):
        return {"XAUUSD": [object()]}
    monkeypatch.setattr(orch, "_training_bars", bars)
    monkeypatch.setattr(orch, "_training_compute", fail)
    await db.connect()
    try:
        with pytest.raises(RuntimeError, match="worker failed"):
            await orch.run_research_pretrain(window_bars=20160)
        status = await orch.get_research_status()
        assert status["running"] is False
        assert status["phase"] is None
        assert status["training"]["status"] == "failed"
        assert status["training"]["elapsed_seconds"] >= 0
        assert status["training"]["window_bars"] == 20160
    finally:
        await db.close()
