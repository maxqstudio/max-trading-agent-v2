from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.core.config import TradingConfig, EnvSettings
from backend.core.models import DLPrediction, MarketRegime, Side, TickSnapshot, TradeSignal
from backend.engine.orchestrator import TradingOrchestrator
from backend.storage.database import Database
from backend.llm.router import LLMRouter


def setup(tmp_path):
    cfg = TradingConfig()
    cfg.app.database_path = str(tmp_path / "agent.db")
    cfg.app.snapshots_dir = str(tmp_path / "snapshots")
    cfg.app.kill_switch_path = str(tmp_path / "kill.json")
    cfg.shields.news_blackout_enabled = False
    cfg.shields.rollover_blackout_enabled = False
    cfg.shields.friday_flatten_enabled = False
    cfg.risk.max_cost_to_risk_ratio = .5
    cfg.filters.block_breakout_in_ranging = False
    db = Database(cfg.app.database_path)
    orch = TradingOrchestrator(cfg, EnvSettings(_env_file=None), db, llm_router=LLMRouter(resolved=[]))
    orch.ticks["XAUUSD"] = TickSnapshot(symbol="XAUUSD", bid=2650., ask=2650.1, spread_points=10)
    orch.dl_net.trained = True
    orch.ml_labeler.trained = True
    return orch, db


async def scan(orch, monkeypatch, probability=.8, candidates=None, dl=None):
    from backend.engine.paper_cohorts import scan_cohorts
    if probability is not None:
        monkeypatch.setattr(orch.ml_labeler, "predict_win_probability", lambda _: probability)
    signal = TradeSignal(symbol="XAUUSD", strategy_id="micro_breakout", side=Side.BUY,
        entry_price=2650.1, sl_price=2645., tp_price=2660., atr=2., confidence=.8, regime=MarketRegime.RANGING)
    from backend.features.indicators import compute_indicator_snapshot
    from backend.core.models import Bar
    bars = [Bar(symbol="XAUUSD",timestamp=1736150400+i*60,open=2650.,high=2651.,low=2649.,close=2650.) for i in range(80)]
    assess = SimpleNamespace(regime=MarketRegime.RANGING,indicators=compute_indicator_snapshot(bars))
    await scan_cohorts(orch, "XAUUSD", signals=candidates or [signal], bars=bars, assess=assess,
        spec=orch.specs["XAUUSD"], dl=dl or DLPrediction(prob_up=.8,prob_down=.1,prob_flat=.1),
        spread_pts=10., htf=(0,0), ichi=0, previous_day=None)


@pytest.mark.parametrize(
    "verdict,expected_books",
    [
        ("off", {"full"}),
        ("approve", {"full", "veto"}),
        ("reject", {"full"}),
        ("error", {"full"}),
        ("reduce", {"full", "veto"}),
    ],
)
@pytest.mark.asyncio
async def test_two_modes_run_in_parallel_full_without_llm_and_veto_through_llm(tmp_path,monkeypatch,verdict,expected_books):
    import asyncio
    orch,db=setup(tmp_path)
    if verdict!="off":
        orch.supervisor=SimpleNamespace(active=True,uses_per_trade_review=lambda _:True,
            review=AsyncMock(return_value=SimpleNamespace(error="down" if verdict=="error" else "",
                allows_entry=verdict not in ("reject","error"),size_multiplier=.5 if verdict=="reduce" else 1.)))
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        await asyncio.gather(*orch._cohort_tasks)
        positions=orch.paper_snapshot()["positions"]
        assert {p["book"] for p in positions}==expected_books
        assert len(positions)==len(expected_books)
        assert len(orch.paper_books)==2
        frame=orch.signal_diagnostics[0]
        assert frame["stages"]["ML"]["status"]=="PASS"
        assert frame["stages"]["ENTRY"]["status"]=="OPEN"
        assert frame["stages"]["DL"]["status"]=="INFO"
    finally:
        await orch.stop_background_tasks()
        await db.close()


@pytest.mark.asyncio
async def test_pending_llm_opens_full_immediately_without_duplicate_llm_review(tmp_path,monkeypatch):
    import asyncio
    orch,db=setup(tmp_path)
    release=asyncio.Event()
    async def review(_):
        await release.wait()
        return SimpleNamespace(error="",allows_entry=False,size_multiplier=0.)
    orch.supervisor=SimpleNamespace(active=True,uses_per_trade_review=lambda _:True,review=review)
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        await scan(orch,monkeypatch)
        # Full Entry opens immediately without waiting for LLM; only 1 pending LLM task
        assert {p["book"] for p in orch.paper_snapshot()["positions"]}=={"full"}
        assert len(orch._cohort_tasks)==1
        release.set()
        await asyncio.gather(*orch._cohort_tasks)
        assert {p["book"] for p in orch.paper_snapshot()["positions"]}=={"full"}
        assert orch.paper_books["full"].positions["XAUUSD"].veto=="REJECT"
    finally:
        release.set()
        await orch.stop_background_tasks()
        await db.close()


@pytest.mark.parametrize("guard",["killed","paused","minimum_lot","stale_quote"])
@pytest.mark.asyncio
async def test_two_modes_respect_hard_risk_guards(tmp_path,monkeypatch,guard):
    orch,db=setup(tmp_path)
    if guard in ("killed","paused"):setattr(orch.risk,guard,True)
    elif guard=="minimum_lot":orch.specs["XAUUSD"].volume_min=10.
    else:orch.ticks["XAUUSD"].timestamp_ms-=60000
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        assert not orch.paper_snapshot()["positions"]
    finally:await db.close()


@pytest.mark.asyncio
async def test_ml_rejection_withholds_both_modes(tmp_path,monkeypatch):
    orch,db=setup(tmp_path)
    await db.connect()
    try:
        await scan(orch,monkeypatch,probability=.01)
        assert not orch.paper_snapshot()["positions"]
        assert orch.signal_diagnostics[0]["stages"]["ML"]["status"]=="REJECT"
        assert "LLM" not in orch.signal_diagnostics[0]["stages"]
    finally:await db.close()


@pytest.mark.asyncio
async def test_dl_supplies_ml_features_without_independent_veto(tmp_path,monkeypatch):
    from backend.features.dataset import META_FEATURE_NAMES
    orch,db=setup(tmp_path)
    captured=[]
    monkeypatch.setattr(orch.ml_labeler,"predict_win_probability",lambda x:captured.append(x.copy()) or .8)
    await db.connect()
    try:
        await scan(orch,monkeypatch,probability=None,dl=DLPrediction(prob_up=.1,prob_down=.8,prob_flat=.1))
        assert len(orch.paper_snapshot()["positions"])==1
        assert captured[0][META_FEATURE_NAMES.index("dl_prob_align")]==.1
    finally:await db.close()


@pytest.mark.asyncio
async def test_restart_keeps_one_position_and_diagnostics(tmp_path,monkeypatch):
    orch,db=setup(tmp_path)
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        restored,_=setup(tmp_path)
        restored.db=db
        await restored.initialize_from_storage()
        await scan(restored,monkeypatch)
        assert restored.paper_snapshot()==orch.paper_snapshot()
        assert list(restored.signal_diagnostics)==list(orch.signal_diagnostics)
    finally:await db.close()
