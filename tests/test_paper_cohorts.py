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
    cfg.risk.max_cost_to_risk_ratio = .5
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


@pytest.mark.parametrize("stage,target",[("ml_reject","raw"),("dl_reject","ml"),("rl1_reject","ml_dl"),
    ("rl2_off","ml_dl_rl1"),("llm_off","ml_dl_rl1_rl2"),("all_pass","full")])
@pytest.mark.asyncio
async def test_and_pipeline_opens_only_highest_completed_category(tmp_path,monkeypatch,stage,target):
    import asyncio
    orch,db=setup(tmp_path)
    probability=.01 if stage=="ml_reject" else .8
    dl=DLPrediction(prob_up=.1,prob_down=.8,prob_flat=.1) if stage=="dl_reject" else None
    candidates=None
    if stage=="rl2_off":orch.config.ai.rl_exit_enabled=False
    if stage=="all_pass":
        orch.supervisor=SimpleNamespace(active=True,uses_per_trade_review=lambda _:True,
            review=AsyncMock(return_value=SimpleNamespace(error="",allows_entry=True,size_multiplier=1.)))
    if stage=="rl1_reject":
        base=dict(symbol="XAUUSD",side=Side.BUY,entry_price=2650.1,sl_price=2645.,tp_price=2660.,atr=2.,regime=MarketRegime.RANGING)
        candidates=[TradeSignal(**base,strategy_id="micro_breakout",confidence=.9),TradeSignal(**base,strategy_id="liquidity_sweep",confidence=.7)]
        monkeypatch.setattr(orch.bandit,"get_weights",lambda *a,**kw:{"micro_breakout":0.,"liquidity_sweep":1.})
        monkeypatch.setattr(orch.ml_labeler,"predict_win_probability",lambda x:.1 if x[5] else .8)
        probability=None
    await db.connect()
    try:
        await scan(orch,monkeypatch,probability=probability,candidates=candidates,dl=dl)
        await asyncio.gather(*orch._cohort_tasks)
        snapshot=orch.paper_snapshot()
        assert len(snapshot["positions"])==1
        assert snapshot["positions"][0]["book"]==target
        assert {name for name,book in orch.paper_books.items() if book.positions}=={target}
        assert sum(e.metadata.get("reason")=="OPEN" for e in orch.recent_decisions)==1
        if target=="full":
            assert not any(b.positions for name,b in orch.paper_books.items() if name!="full")
    finally:
        await orch.stop_background_tasks()
        await db.close()


@pytest.mark.asyncio
async def test_ml_rejection_cannot_be_overridden_by_dl_or_rl(tmp_path,monkeypatch):
    orch,db=setup(tmp_path)
    def must_not_run(*a,**kw):raise AssertionError("RL1 must wait for ML AND DL")
    monkeypatch.setattr(orch.bandit,"get_weights",must_not_run)
    await db.connect()
    try:
        await scan(orch,monkeypatch,probability=.01)
        assert set(name for name,b in orch.paper_books.items() if b.positions)=={"raw"}
        assert orch.paper_books["ml"].decisions["XAUUSD"]["component"]=="ML"
        assert not orch.paper_books["ml_dl"].decisions
    finally:await db.close()


@pytest.mark.asyncio
async def test_pending_llm_opens_no_lower_category_and_rejection_routes_once(tmp_path,monkeypatch):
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
        assert not any(b.positions for b in orch.paper_books.values())
        assert len(orch._cohort_tasks)==1
        release.set()
        await asyncio.gather(*orch._cohort_tasks)
        assert {name for name,b in orch.paper_books.items() if b.positions}=={"ml_dl_rl1_rl2"}
        assert orch.paper_books["full"].decisions["XAUUSD"]["component"]=="LLM"
    finally:
        release.set()
        await orch.stop_background_tasks()
        await db.close()


@pytest.mark.parametrize("guard",["killed","paused","minimum_lot","stale_quote"])
@pytest.mark.asyncio
async def test_hard_risk_gates_never_fall_back_to_a_lower_category(tmp_path,monkeypatch,guard):
    orch,db=setup(tmp_path)
    if guard in ("killed","paused"):setattr(orch.risk,guard,True)
    elif guard=="minimum_lot":orch.specs["XAUUSD"].volume_min=10.
    else:orch.ticks["XAUUSD"].timestamp_ms-=60000
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        assert not any(b.positions for b in orch.paper_books.values())
    finally:await db.close()


@pytest.mark.asyncio
async def test_restart_does_not_duplicate_or_reclassify_existing_position(tmp_path,monkeypatch):
    orch,db=setup(tmp_path)
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        before=orch.paper_snapshot()
        restored,_=setup(tmp_path)
        restored.db=db
        await restored.initialize_from_storage()
        await scan(restored,monkeypatch,probability=.01)
        assert restored.paper_snapshot()==before
    finally:await db.close()


@pytest.mark.asyncio
async def test_partial_exit_cash_is_settled_once_after_restart(tmp_path,monkeypatch):
    from backend.core.models import RLExitAction, utc_now_ms
    from backend.engine.paper_cohorts import PAPER_BOOKS
    orch,db=setup(tmp_path)
    monkeypatch.setattr(orch.rl_exit,"select_action",lambda *a,**kw:RLExitAction.PARTIAL_50)
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        name="ml_dl_rl1_rl2"
        volume=orch.paper_books[name].positions["XAUUSD"].volume
        await orch._update_paper_positions_on_tick(orch.ticks["XAUUSD"],utc_now_ms()//1000)
        assert orch.paper_books[name].positions["XAUUSD"].already_partial
        restored,_=setup(tmp_path)
        restored.db=db
        await restored.initialize_from_storage()
        monkeypatch.setattr(restored.rl_exit,"select_action",lambda *a,**kw:RLExitAction.HOLD)
        tick=restored.ticks["XAUUSD"].model_copy(update={"bid":2640.,"ask":2640.1})
        await restored._update_paper_positions_on_tick(tick,utc_now_ms()//1000)
        trade=(await db.list_trades(version_id=PAPER_BOOKS[name]))[0]
        assert trade.volume==volume
        assert restored.paper_snapshot()["equity"]==pytest.approx(10000+trade.pnl_money)
    finally:await db.close()


@pytest.mark.asyncio
async def test_ml_features_are_independent_and_production_inference_works(tmp_path,monkeypatch):
    import numpy as np
    from backend.features.dataset import META_FEATURE_NAMES
    orch,db=setup(tmp_path)
    rng=np.random.default_rng(42)
    x=rng.normal(size=(80,len(META_FEATURE_NAMES)))
    assert orch.ml_labeler.fit_purged_walk_forward(x,(x[:,0]>0).astype(int))["trained"]==1.
    await db.connect()
    try:
        await scan(orch,monkeypatch,probability=None)
        positions=orch.paper_snapshot()["positions"]
        assert len(positions)==1
        p=next(p for b in orch.paper_books.values() for p in b.positions.values())
        assert p.entry_features[META_FEATURE_NAMES.index("dl_prob_align")]==DLPrediction().prob_up
    finally:await db.close()


@pytest.mark.asyncio
async def test_all_ai_trade_is_learned_and_recorded_once(tmp_path,monkeypatch):
    import asyncio
    from unittest.mock import Mock
    from backend.core.models import utc_now_ms
    orch,db=setup(tmp_path)
    orch.supervisor=SimpleNamespace(active=True,uses_per_trade_review=lambda _:True,
        review=AsyncMock(return_value=SimpleNamespace(error="",allows_entry=True,size_multiplier=1.)))
    learned=Mock(wraps=orch.bandit.update)
    monkeypatch.setattr(orch.bandit,"update",learned)
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        await asyncio.gather(*orch._cohort_tasks)
        tick=orch.ticks["XAUUSD"].model_copy(update={"bid":2670.,"ask":2670.1})
        await orch._update_paper_positions_on_tick(tick,utc_now_ms()//1000)
        await orch._update_paper_positions_on_tick(tick,utc_now_ms()//1000)
        assert len(await db.list_trades())==1
        assert (await (await db.conn.execute("SELECT COUNT(*) FROM experiences")).fetchone())[0]==1
        assert learned.call_count==1
        assert orch.veto_scoreboard()[0]["verdict"]=="APPROVE"
    finally:
        await orch.stop_background_tasks()
        await db.close()


@pytest.mark.asyncio
async def test_veto_logs_once_per_opportunity_and_again_for_a_new_setup(tmp_path):
    from backend.engine.paper_cohorts import explain
    orch,db=setup(tmp_path)
    await db.connect()
    try:
        orch.paper_books["raw"].scanned["XAUUSD"]=1
        await explain(orch,"ml","XAUUSD","ML_FILTER","ML rejected setup")
        await explain(orch,"ml","XAUUSD","ML_FILTER","ML rejected setup")
        assert len(orch.recent_decisions)==1
        orch.paper_books["raw"].scanned["XAUUSD"]=2
        await explain(orch,"ml","XAUUSD","ML_FILTER","ML rejected setup")
        assert len(orch.recent_decisions)==2
        assert all(e.metadata["component"]=="ML" for e in orch.recent_decisions)
    finally:await db.close()
