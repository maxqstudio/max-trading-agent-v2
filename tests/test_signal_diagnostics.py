import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from backend.api.routes import create_app
from backend.core.models import DLPrediction,utc_now_ms
from test_paper_cohorts import setup,scan


@pytest.mark.asyncio
async def test_diagnostics_api_is_authenticated_and_explains_ml_rejection(tmp_path,monkeypatch):
    orch,db=setup(tmp_path)
    orch.env.control_api_token="c"*32
    await db.connect()
    try:
        await scan(orch,monkeypatch,probability=.01)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(orch)),base_url="http://test") as client:
            assert (await client.get("/api/signal-diagnostics")).status_code==401
            res=await client.get("/api/signal-diagnostics",headers={"X-Control-Token":"c"*32})
            frame=res.json()["frames"][0]
            assert frame["symbol"]=="XAUUSD" and frame["source"]=="PAPER"
            assert frame["stages"]["RL1"]["status"]=="SELECTED"
            assert frame["stages"]["DL"]["status"]=="INFO"
            assert frame["stages"]["ML"]["status"]=="REJECT"
            assert "cutoff" in frame["stages"]["ML"]["detail"]
            assert "ENTRY" not in frame["stages"]
            assert not await db.list_trades()
    finally:await db.close()


@pytest.mark.asyncio
async def test_final_llm_diagnostic_and_closed_rl2_trace_survive_restart(tmp_path,monkeypatch):
    orch,db=setup(tmp_path)
    orch.supervisor=SimpleNamespace(active=True,uses_per_trade_review=lambda _:True,
        review=AsyncMock(return_value=SimpleNamespace(error="",allows_entry=False,size_multiplier=0.)))
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        await asyncio.gather(*orch._cohort_tasks)
        frame=orch.signal_diagnostics[0]
        assert frame["stages"]["LLM"]["status"]=="REJECT"
        assert "Full Entry" in frame["stages"]["ENTRY"]["detail"]
        tick=orch.ticks["XAUUSD"].model_copy(update={"bid":2670.,"ask":2670.1})
        await orch._update_paper_positions_on_tick(tick,utc_now_ms()//1000)
        assert frame["stages"]["ENTRY"]["status"]=="CLOSED"
        assert "R" in frame["stages"]["ENTRY"]["detail"]
        restored,_=setup(tmp_path)
        restored.db=db
        await restored.initialize_from_storage()
        assert list(restored.signal_diagnostics)==list(orch.signal_diagnostics)
    finally:
        await orch.stop_background_tasks()
        await db.close()


@pytest.mark.asyncio
async def test_diagnostic_buffer_is_bounded_and_deduplicates_opportunity_ids(tmp_path):
    orch,db=setup(tmp_path)
    await db.connect()
    try:
        for i in range(200):orch.signal_diagnostics.append({"id":str(i)})
        empty=dict(signal=None,dl=DLPrediction(),candidates=[])
        await orch.start_signal_diagnostic("XAUUSD",1,empty,"PAPER")
        assert len(orch.signal_diagnostics)==200
        await orch.start_signal_diagnostic("XAUUSD",1,empty,"PAPER")
        assert len(orch.signal_diagnostics)==200
        assert sum(row["id"]=="PAPER:XAUUSD:1" for row in orch.signal_diagnostics)==1
        assert (await db.get_kv("signal_diagnostics_v1"))[0]["stages"]["RAW"]["status"]=="NO_SETUP"
    finally:await db.close()


@pytest.mark.asyncio
async def test_entry_filter_rejection_is_visible_in_diagnostics(tmp_path,monkeypatch):
    orch,db=setup(tmp_path)
    monkeypatch.setattr(orch,"_entry_filter",lambda *a,**k:SimpleNamespace(code="HTF_AGAINST",detail="HTF direction opposes entry"))
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        assert not orch.paper_snapshot()["positions"]
        stage=orch.signal_diagnostics[0]["stages"]["RISK"]
        assert stage["status"]=="REJECT" and "HTF_AGAINST" in stage["detail"]
    finally:await db.close()

@pytest.mark.asyncio
async def test_diagnostic_history_api_respects_selected_gold_market(tmp_path):
    orch,db=setup(tmp_path)
    orch.env.control_api_token='c'*32
    orch.config.instruments.entry_symbols=['XAUUSD']
    history=[{'id':'gold','symbol':'XAUUSD'},{'id':'forex','symbol':'EURUSD'}]
    orch.signal_diagnostics.extend(history)
    await db.connect()
    try:
        await db.set_kv('signal_diagnostics_v1',history,utc_now_ms())
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(orch)),base_url='http://test',headers={'X-Control-Token':'c'*32}) as client:
            assert [r['symbol'] for r in (await client.get('/api/signal-diagnostics')).json()['frames']]==['XAUUSD']
        restored,_=setup(tmp_path)
        restored.config.instruments.entry_symbols=['XAUUSD']
        restored.db=db
        await restored.initialize_from_storage()
        assert [r['symbol'] for r in restored.signal_diagnostics]==['XAUUSD']
    finally:await db.close()
