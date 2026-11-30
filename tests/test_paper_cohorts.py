from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.core.config import TradingConfig, EnvSettings
from backend.core.models import DLPrediction, MarketRegime, Side, TickSnapshot, TradeSignal
from backend.engine.orchestrator import TradingOrchestrator
from backend.storage.database import Database


def setup(tmp_path):
    cfg = TradingConfig()
    cfg.app.database_path = str(tmp_path / "agent.db")
    cfg.app.snapshots_dir = str(tmp_path / "snapshots")
    cfg.app.kill_switch_path = str(tmp_path / "kill.json")
    cfg.shields.news_blackout_enabled = False
    cfg.shields.rollover_blackout_enabled = False
    cfg.risk.max_cost_to_risk_ratio = .5
    db = Database(cfg.app.database_path)
    orch = TradingOrchestrator(cfg, EnvSettings(_env_file=None), db)
    orch.ticks["XAUUSD"] = TickSnapshot(symbol="XAUUSD", bid=2650., ask=2650.1, spread_points=10)
    orch.dl_net.trained = True
    orch.ml_labeler.trained = True
    return orch, db


async def scan(orch, monkeypatch, probability=.8, candidates=None):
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
        spec=orch.specs["XAUUSD"], dl=DLPrediction(prob_up=.8,prob_down=.1,prob_flat=.1),
        spread_pts=10., htf=(0,0), ichi=0, previous_day=None)


@pytest.mark.asyncio
async def test_six_cohorts_and_ml_gate_cannot_filter_no_veto(tmp_path, monkeypatch):
    orch, db = setup(tmp_path)
    await db.connect()
    try:
        await scan(orch, monkeypatch, probability=.01)
        assert list(orch.paper_books) == ["raw","ml","ml_dl","ml_dl_rl1","ml_dl_rl1_rl2","full"]
        assert "XAUUSD" in orch.paper_books["raw"].positions
        assert all(not b.positions for name,b in orch.paper_books.items() if name != "raw")
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_ml_only_cannot_consume_dl_predictions(tmp_path, monkeypatch):
    from backend.features.dataset import META_FEATURE_NAMES
    orch, db = setup(tmp_path)
    await db.connect()
    try:
        await scan(orch, monkeypatch)
        column = META_FEATURE_NAMES.index("dl_prob_align")
        neutral = DLPrediction().prob_up
        assert orch.paper_books["ml"].positions["XAUUSD"].entry_features[column] == neutral
        assert orch.paper_books["ml_dl"].positions["XAUUSD"].entry_features[column] == .8
        assert orch.paper_books["raw"].positions["XAUUSD"].entry_features[column] == neutral
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_rl1_changes_strategy_selection_only_in_rl1_cohorts(tmp_path, monkeypatch):
    orch, db = setup(tmp_path)
    monkeypatch.setattr(orch.bandit,"get_weights",lambda *a,**kw:{"micro_breakout":0.,"liquidity_sweep":1.})
    base = dict(symbol="XAUUSD",side=Side.BUY,entry_price=2650.1,sl_price=2645.,tp_price=2660.,atr=2.,regime=MarketRegime.RANGING)
    candidates=[TradeSignal(**base,strategy_id="micro_breakout",confidence=.9),TradeSignal(**base,strategy_id="liquidity_sweep",confidence=.7)]
    await db.connect()
    try:
        await scan(orch,monkeypatch,candidates=candidates)
        assert all(orch.paper_books[name].positions["XAUUSD"].strategy_id == "micro_breakout" for name in ("raw","ml","ml_dl"))
        assert all(orch.paper_books[name].positions["XAUUSD"].strategy_id == "liquidity_sweep" for name in ("ml_dl_rl1","ml_dl_rl1_rl2"))
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_rl2_exit_cannot_change_lower_cohort_exits(tmp_path, monkeypatch):
    from backend.core.models import RLExitAction, utc_now_ms
    from backend.engine.paper_cohorts import PAPER_BOOKS
    orch, db = setup(tmp_path)
    monkeypatch.setattr(orch.rl_exit,"select_action",lambda *a,**kw:RLExitAction.EXIT_NOW)
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        await orch._update_paper_positions_on_tick(orch.ticks["XAUUSD"],utc_now_ms()//1000)
        assert all(orch.paper_books[name].positions for name in ("raw","ml","ml_dl","ml_dl_rl1"))
        assert not orch.paper_books["ml_dl_rl1_rl2"].positions
        closed=await db.list_trades(version_id=PAPER_BOOKS["ml_dl_rl1_rl2"])
        assert len(closed)==1 and closed[0].exit_reason == "RL_EXIT"
    finally:
        await db.close()


@pytest.mark.parametrize("guard",["killed","paused","minimum_lot","stale_quote"])
@pytest.mark.asyncio
async def test_common_hard_guards_apply_to_all_cohorts(tmp_path,monkeypatch,guard):
    orch,db=setup(tmp_path)
    if guard in ("killed","paused"):
        setattr(orch.risk,guard,True)
    elif guard == "minimum_lot":
        orch.specs["XAUUSD"].volume_min=10.
    else:
        orch.ticks["XAUUSD"].timestamp_ms-=60000
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        assert not any(b.positions for b in orch.paper_books.values())
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_same_bar_and_restart_do_not_reopen_closed_opportunity(tmp_path,monkeypatch):
    from backend.core.models import utc_now_ms
    orch,db=setup(tmp_path)
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        tick=orch.ticks["XAUUSD"].model_copy(update={"bid":2640.,"ask":2640.1})
        await orch._update_paper_positions_on_tick(tick,utc_now_ms()//1000)
        await scan(orch,monkeypatch)
        assert not any(b.positions for b in orch.paper_books.values())
        restored,_=setup(tmp_path)
        restored.db=db
        await restored.initialize_from_storage()
        restored.ml_labeler.trained=restored.dl_net.trained=True
        await scan(restored,monkeypatch)
        assert not any(b.positions for b in restored.paper_books.values())
    finally:
        await db.close()


@pytest.mark.parametrize("missing,allowed",[("ml",{"raw"}),("dl",{"raw","ml"}),("rl2",{"raw","ml","ml_dl","ml_dl_rl1"})])
@pytest.mark.asyncio
async def test_unavailable_components_are_reported_without_fake_ablation(tmp_path,monkeypatch,missing,allowed):
    orch,db=setup(tmp_path)
    if missing=="ml":orch.ml_labeler.trained=False
    if missing=="dl":orch.dl_net.trained=False
    if missing=="rl2":orch.config.ai.rl_exit_enabled=False
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        assert {name for name,b in orch.paper_books.items() if b.positions} == allowed
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_slow_llm_does_not_block_other_paper_cohorts(tmp_path,monkeypatch):
    import asyncio
    orch,db=setup(tmp_path)
    release=asyncio.Event()
    async def review(_):
        await release.wait()
        return SimpleNamespace(error="",allows_entry=True,size_multiplier=.5)
    orch.supervisor=SimpleNamespace(active=True,uses_per_trade_review=lambda _:True,review=review)
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        assert len([b for b in orch.paper_books.values() if b.positions]) == 5
        assert orch._cohort_tasks and not orch.paper_books["full"].positions
        release.set()
        await asyncio.gather(*orch._cohort_tasks)
        assert orch.paper_books["full"].positions
        assert orch.paper_books["full"].positions["XAUUSD"].volume < orch.paper_books["ml_dl_rl1_rl2"].positions["XAUUSD"].volume
    finally:
        release.set()
        await orch.stop_background_tasks()
        await db.close()


@pytest.mark.asyncio
async def test_partial_rl2_settlement_survives_restart_and_is_not_counted_twice(tmp_path,monkeypatch):
    from backend.core.models import RLExitAction, utc_now_ms
    from backend.engine.paper_cohorts import PAPER_BOOKS
    orch,db=setup(tmp_path)
    monkeypatch.setattr(orch.rl_exit,"select_action",lambda *a,**kw:RLExitAction.PARTIAL_50)
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        name="ml_dl_rl1_rl2"
        original=orch.paper_books[name].positions["XAUUSD"].volume
        await orch._update_paper_positions_on_tick(orch.ticks["XAUUSD"],utc_now_ms()//1000)
        p=orch.paper_books[name].positions["XAUUSD"]
        assert p.already_partial and p.volume < original
        assert orch.paper_books[name].equity == pytest.approx(10000+p.partial_realized)
        restored,_=setup(tmp_path)
        restored.db=db
        await restored.initialize_from_storage()
        monkeypatch.setattr(restored.rl_exit,"select_action",lambda *a,**kw:RLExitAction.HOLD)
        assert restored.paper_books[name].positions["XAUUSD"].already_partial
        tick=restored.ticks["XAUUSD"].model_copy(update={"bid":2640.,"ask":2640.1})
        await restored._update_paper_positions_on_tick(tick,utc_now_ms()//1000)
        trade=(await db.list_trades(version_id=PAPER_BOOKS[name]))[0]
        assert trade.volume == original
        assert restored.paper_books[name].equity == pytest.approx(10000+trade.pnl_money)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_paper_risk_uses_own_capital_not_mt5_account(tmp_path,monkeypatch):
    orch,db=setup(tmp_path)
    orch.account.balance=orch.account.equity=1.
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        assert all(b.equity==10000 for b in orch.paper_books.values())
        assert all(orch.paper_books[name].positions for name in list(orch.paper_books)[:-1])
        volumes={orch.paper_books[name].positions["XAUUSD"].volume for name in list(orch.paper_books)[:-1]}
        assert len(volumes)==1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_cohort_scan_uses_production_calibrated_ml_inference(tmp_path,monkeypatch):
    import numpy as np
    from backend.features.dataset import META_FEATURE_NAMES
    orch,db=setup(tmp_path)
    rng=np.random.default_rng(42)
    x=rng.normal(size=(80,len(META_FEATURE_NAMES)))
    y=(x[:,0]>0).astype(int)
    assert orch.ml_labeler.fit_purged_walk_forward(x,y)["trained"] == 1.
    await db.connect()
    try:
        await scan(orch,monkeypatch,probability=None)
        assert orch.paper_books["raw"].positions
        assert orch.paper_books["ml"].status in ("Tracking","ML rejected setup")
        assert orch.paper_books["ml_dl"].status in ("Tracking","ML rejected setup")
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_raw_reports_actual_risk_rejection_per_symbol_without_ml_veto(tmp_path,monkeypatch):
    orch,db=setup(tmp_path)
    orch.config.risk.max_spread_atr_ratio=.001
    await db.connect()
    try:
        await scan(orch,monkeypatch,probability=.01)
        assert orch.paper_books["raw"].decisions["XAUUSD"]["code"] == "SPREAD_ATR_GATE"
        assert orch.paper_books["ml"].decisions["XAUUSD"]["code"] == "ML_FILTER"
        assert any(e.metadata.get("book")=="raw" and e.metadata.get("reason")=="SPREAD_ATR_GATE" for e in orch.recent_decisions)
    finally:
        await db.close()


@pytest.mark.parametrize("symbol",["XAUUSD","EURUSD","GBPUSD","USDJPY"])
@pytest.mark.asyncio
async def test_full_bar_pipeline_raw_can_enter_each_market_despite_ml_rejection(tmp_path,monkeypatch,symbol):
    from backend.core.models import Bar, utc_now_ms
    from backend.features.indicators import compute_indicator_snapshot
    orch,db=setup(tmp_path)
    spec=orch.specs[symbol]
    price={"XAUUSD":2650.,"EURUSD":1.1,"GBPUSD":1.3,"USDJPY":150.}[symbol]
    atr=spec.point*100
    bars=[Bar(symbol=symbol,timestamp=1736150400+i*60,open=price,close=price,
              high=price+atr,low=price-atr,spread_points=2.) for i in range(80)]
    orch.bars[symbol].extend(bars)
    orch.ticks[symbol]=TickSnapshot(symbol=symbol,bid=price,ask=price+2*spec.point,spread_points=2.)
    assessment=SimpleNamespace(regime=MarketRegime.RANGING,indicators=compute_indicator_snapshot(bars))
    signal=TradeSignal(symbol=symbol,strategy_id="micro_breakout",side=Side.BUY,
        entry_price=price+2*spec.point,sl_price=price-3*atr,tp_price=price+6*atr,
        atr=atr,confidence=.8,regime=MarketRegime.RANGING)
    monkeypatch.setattr("backend.engine.orchestrator.classify_regime",lambda _:assessment)
    monkeypatch.setattr(orch.suite,"scan_all",lambda *a,**kw:[signal])
    monkeypatch.setattr(orch.dl_net,"predict",lambda _:DLPrediction())
    monkeypatch.setattr(orch.ml_labeler,"predict_win_probability",lambda _:.01)
    monkeypatch.setattr(orch,"_scan_shadow_challenger",AsyncMock())
    def cohort_bandit(*a,**kw):
        assert symbol in orch.paper_books["raw"].positions
        assert orch.paper_books["ml"].decisions[symbol]["code"]=="ML_FILTER"
        return {"micro_breakout":.25}
    monkeypatch.setattr(orch.bandit,"get_weights",cohort_bandit)
    await db.connect()
    try:
        await orch._evaluate_symbol_on_bar_close(bars[-1],utc_now_ms()//1000)
        assert symbol in orch.paper_books["raw"].positions
        assert all(not b.positions for name,b in orch.paper_books.items() if name!="raw")
        assert orch.paper_books["raw"].decisions[symbol]["code"]=="OPEN"
        assert orch.paper_books["ml"].decisions[symbol]["code"]=="ML_FILTER"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_llm_reject_only_affects_last_cohort(tmp_path, monkeypatch):
    orch, db = setup(tmp_path)
    orch.supervisor = SimpleNamespace(active=True, uses_per_trade_review=lambda _: True,
        review=AsyncMock(return_value=SimpleNamespace(error="",allows_entry=False,size_multiplier=1.,decision="REJECT")))
    await db.connect()
    try:
        await scan(orch, monkeypatch)
        import asyncio
        if orch._cohort_tasks:
            await asyncio.gather(*orch._cohort_tasks)
        assert all("XAUUSD" in orch.paper_books[name].positions for name in list(orch.paper_books)[:-1])
        assert not orch.paper_books["full"].positions
        assert not orch.order_sm._queue
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_cohort_restart_preserves_old_history_without_reusing_old_capital(tmp_path, monkeypatch):
    orch, db = setup(tmp_path)
    await db.connect()
    try:
        legacy={"normal":{"equity":1234.,"positions":[]},"hitrun":{"equity":456.,"positions":[]}}
        await db.set_kv("paper_books",legacy,1)
        await orch.initialize_from_storage()
        await scan(orch, monkeypatch)
        restored,_ = setup(tmp_path)
        restored.db=db
        await restored.initialize_from_storage()
        assert restored.paper_books["raw"].positions
        assert restored.paper_books["raw"].equity == 10000
        assert await db.get_kv("paper_books") == legacy
    finally:
        await db.close()
