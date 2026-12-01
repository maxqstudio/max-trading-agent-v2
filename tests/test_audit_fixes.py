from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from backend.bridge.state_machine import IdempotentOrderStateMachine
from backend.core.config import TradingConfig
from backend.core.models import (
    Bar,
    DLPrediction,
    LivePosition,
    MarketRegime,
    OrderAck,
    OrderAction,
    OrderCommand,
    OrderStatus,
    RLExitAction,
    Side,
    TickSnapshot,
    TradeSignal,
    utc_now_ms,
)
from backend.engine.orchestrator import ShadowPosition, TradingOrchestrator
from backend.evolution.backtester import CausalBacktester
from backend.evolution.experience_hub import UnifiedExperienceHub
from backend.evolution.sequence_net import SequenceConvNet
from backend.features.dataset import META_FEATURE_NAMES
from backend.risk.manager import DEFAULT_SPECS
from backend.storage.database import Database
from test_journal_origin import trade
from test_paper_cohorts import scan, setup


def test_untrained_sequence_convnet_returns_neutral_prediction() -> None:
    net = SequenceConvNet(seed=123)
    assert net.trained is False
    x = np.ones((32, 8), dtype=np.float64) * 2.5
    pred = net.predict(x)
    assert pred == DLPrediction(trained=False)
    assert (pred.prob_down, pred.prob_flat, pred.prob_up, pred.vol_expansion) == (0.33, 0.34, 0.33, 0.5)


@pytest.mark.asyncio
async def test_rl2_paper_guard_and_all_actions_update_q_table(tmp_path, monkeypatch) -> None:
    orch, db = setup(tmp_path)
    orch.dl_net.trained = False  # Untrained DL must not claim opposition
    await db.connect()
    try:
        now = utc_now_ms() // 1000
        # 1. Untrained DL + small heat (-0.05R) after 10 bars must NOT trigger EXIT_NOW
        p = ShadowPosition(
            symbol="XAUUSD",
            strategy_id="micro_breakout",
            regime=MarketRegime.RANGING,
            side=Side.BUY,
            entry_price=2650.0,
            sl=2640.0,
            tp=2670.0,
            risk_dist=10.0,
            open_time=now - 10 * 60,
            ml_conf=0.65,
            dl_conf=0.33,
            spread_pts=10.0,
            version_id="PAPER-FULL-V2-FULL",
            volume=0.10,
            initial_volume=0.10,
        )
        orch.paper_books["full"].positions["XAUUSD"] = p
        tick = TickSnapshot(symbol="XAUUSD", bid=2649.5, ask=2649.6, spread_points=10, timestamp_ms=now * 1000)
        await orch._update_paper_positions_on_tick(tick, now)
        assert "XAUUSD" in orch.paper_books["full"].positions

        # 2. Trained opposing DL + cur_r = -0.10R (> -0.25R guard) must still NOT exit early
        orch.dl_net.trained = True
        orch.dl_preds["XAUUSD"] = DLPrediction(prob_down=0.80, prob_flat=0.10, prob_up=0.10, trained=True)
        p.last_rl_minute = -1
        tick_mild = TickSnapshot(symbol="XAUUSD", bid=2649.0, ask=2649.1, spread_points=10, timestamp_ms=(now + 60) * 1000)
        await orch._update_paper_positions_on_tick(tick_mild, now + 60)
        assert "XAUUSD" in orch.paper_books["full"].positions

        # 3. Deep heat (-0.35R < -0.25R) with opposing trained DL after >=9 bars DOES execute EXIT_NOW and learns EXIT_NOW
        spy = Mock(wraps=orch.rl_exit.update_from_closed_trade)
        monkeypatch.setattr(orch.rl_exit, "update_from_closed_trade", spy)
        p.last_rl_minute = -1
        tick_deep = TickSnapshot(symbol="XAUUSD", bid=2646.5, ask=2646.6, spread_points=10, timestamp_ms=(now + 120) * 1000)
        await orch._update_paper_positions_on_tick(tick_deep, now + 120)
        assert "XAUUSD" not in orch.paper_books["full"].positions
        assert spy.call_count == 1
        assert spy.call_args.args[5] == RLExitAction.EXIT_NOW

        # 4. Live trace helper extracts TIGHT_TRAIL and PARTIAL_50 properly
        assert TradingOrchestrator._last_rl_action_from_trace("HOLD -> MOVE_BE -> TIGHT_TRAIL") == RLExitAction.TIGHT_TRAIL
        assert TradingOrchestrator._last_rl_action_from_trace("HOLD -> PARTIAL_50") == RLExitAction.PARTIAL_50
        assert TradingOrchestrator._last_rl_action_from_trace("HOLD") == RLExitAction.HOLD
    finally:
        await db.close()


def test_backtester_sell_time_expiry_charges_ask_spread(monkeypatch) -> None:
    cfg = TradingConfig()
    cfg.risk.max_spread_atr_ratio = 1.0
    cfg.risk.max_cost_to_risk_ratio = 1.0
    cfg.filters.htf_mode = "off"
    cfg.filters.session_mode = "off"
    cfg.filters.block_breakout_in_ranging = False
    cfg.filters.trend_strategies_require_htf = False

    spec = DEFAULT_SPECS["XAUUSD"]
    spread_pts = 50.0  # 0.50 on XAUUSD
    bars = [
        Bar(
            symbol="XAUUSD",
            timeframe="M1",
            timestamp=1736150400 + i * 60,
            open=2650.0,
            high=2651.0,
            low=2649.0,
            close=2650.0,
            volume=100,
            spread_points=spread_pts,
        )
        for i in range(90)
    ]

    bt = CausalBacktester(slippage_points=0.0)
    fired = {"once": False}

    def fake_scan(self, sym, window, ind, regime, context=None):
        if fired["once"]:
            return []
        fired["once"] = True
        return [
            TradeSignal(
                symbol=sym,
                strategy_id="micro_breakout",
                side=Side.SELL,
                entry_price=2650.0,
                sl_price=2660.0,
                tp_price=2630.0,
                atr=1.0,
                confidence=0.9,
                regime=regime,
            )
        ]

    monkeypatch.setattr("backend.strategies.registry.StrategySuite.scan_all", fake_scan)
    _, trades, _ = bt.run({"XAUUSD": bars}, cfg, specs={"XAUUSD": spec})
    assert len(trades) == 1
    assert trades[0].exit_reason == "TIME_EXPIRY"
    assert trades[0].exit_price == pytest.approx(2650.0 + spread_pts * spec.point, abs=1e-6)


@pytest.mark.asyncio
async def test_paper_review_cohort_passes_real_bandit_weight(tmp_path, monkeypatch) -> None:
    from backend.engine import paper_cohorts

    orch, db = setup(tmp_path)
    captured_weights: list[float] = []
    real_build_context = paper_cohorts.build_context

    def spy_build_context(*args, **kwargs):
        captured_weights.append(kwargs["bandit_weight"])
        return real_build_context(*args, **kwargs)

    monkeypatch.setattr(paper_cohorts, "build_context", spy_build_context)
    orch.supervisor = SimpleNamespace(
        active=True,
        uses_per_trade_review=lambda _: True,
        review=AsyncMock(return_value=SimpleNamespace(error="", allows_entry=True, size_multiplier=1.0)),
    )
    monkeypatch.setattr(orch.bandit, "get_weights", lambda *a, **k: {"micro_breakout": 0.73})
    await db.connect()
    try:
        await scan(orch, monkeypatch)
        await asyncio.gather(*orch._cohort_tasks)
        assert captured_weights == [pytest.approx(0.73, abs=1e-6)]
    finally:
        await orch.stop_background_tasks()
        await db.close()


@pytest.mark.asyncio
async def test_experience_hub_recency_weights_keep_minimum_floor(tmp_path) -> None:
    db = Database(tmp_path / "hub_floor.db")
    await db.connect()
    hub = UnifiedExperienceHub(db)
    try:
        now = 1_750_000_000
        old_ts = now - 30 * 86400
        feats = [0.1] * len(META_FEATURE_NAMES)
        await hub.record(
            trade("old").model_copy(update={"open_time": old_ts, "close_time": old_ts + 60}),
            source="BACKTEST", book="training_ground", features=feats,
        )
        await hub.record(
            trade("new").model_copy(update={"open_time": now - 60, "close_time": now}),
            source="BACKTEST", book="training_ground", features=feats,
        )
        _, _, w = await hub.training_samples(train_cut=now + 60, half_life_days=5.0)
        assert len(w) == 2
        # With min_weight=0.20, 30-day-old sample keeps at least 1/5 the weight of a fresh same-source sample
        assert w[0] > 0.0
        assert (w[1] / w[0]) <= 5.01
    finally:
        await db.close()


def test_optimizer_ml_validation_passes_trained_dl_net(monkeypatch) -> None:
    from backend.bridge.simulator import SimulatedMT5Bridge
    from backend.evolution.optimizer import PurgedWalkForwardOptimizer

    cfg = TradingConfig()
    cfg.ai.dl_epochs = 2
    cfg.evolution.wfo_trials = 4
    cfg.evolution.monte_carlo_iterations = 20
    sim = SimulatedMT5Bridge(symbols=["XAUUSD"], seed=42)
    bars = sim.generate_bootstrap_bars(count=360)

    opt = PurgedWalkForwardOptimizer(seed=42)
    validation_dl_args: list[object] = []
    real_run = opt.backtester.run

    def spy_run(*args, **kwargs):
        if kwargs.get("collect_meta_samples"):
            validation_dl_args.append(kwargs.get("dl_net"))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(opt.backtester, "run", spy_run)
    champion_dl = SequenceConvNet(seed=7)
    champion_dl.trained = True

    rng = np.random.default_rng(7)
    mx = rng.normal(0, 1, size=(100, len(META_FEATURE_NAMES)))
    my = (mx[:, 0] > 0).astype(np.int64)
    mw = np.ones(100, dtype=np.float64)
    opt.run(bars, cfg, champion_dl=champion_dl, ml_samples=(mx, my, mw))
    assert len(validation_dl_args) == 1
    assert validation_dl_args[0] is not None
    assert getattr(validation_dl_args[0], "trained", False) is True


def test_optimizer_keeps_strategy_parameters_frozen_during_calibration() -> None:
    from backend.bridge.simulator import SimulatedMT5Bridge
    from backend.evolution.optimizer import PurgedWalkForwardOptimizer

    cfg = TradingConfig()
    cfg.ai.dl_epochs = 2
    cfg.evolution.monte_carlo_iterations = 20
    sim = SimulatedMT5Bridge(symbols=["XAUUSD"], seed=42)
    bars = sim.generate_bootstrap_bars(count=360)

    rng = np.random.default_rng(7)
    mx = rng.normal(0, 1, size=(100, len(META_FEATURE_NAMES)))
    my = (mx[:, 0] > 0).astype(np.int64)
    mw = np.ones(100, dtype=np.float64)

    res = PurgedWalkForwardOptimizer(seed=42).run(bars, cfg, ml_samples=(mx, my, mw))
    assert res.best_patches == []
    assert res.best_config == cfg


def test_pick_ml_refuses_adoption_when_oos_setups_insufficient() -> None:
    from backend.evolution.optimizer import _pick_ml

    class _StubML:
        trained = True

        def __init__(self, n_samples: int) -> None:
            self.n_samples = n_samples

        def score(self, ox, oy):
            return None  # Too few OOS setups

    champ = _StubML(n_samples=100)
    cand = _StubML(n_samples=500)
    picked, decision = _pick_ml(champ, cand, np.empty((2, 24)), np.array([0, 1]))
    assert picked is champ
    assert decision["adopted"] is False
    assert "insufficient" in decision["reason"]


def test_evaluate_calibration_safety_blocks_oos_regression_and_high_ruin() -> None:
    from backend.core.models import BacktestMetrics
    from backend.evolution.optimizer import evaluate_calibration_safety

    champ = BacktestMetrics(total_trades=40, profit_factor=1.10, max_drawdown_pct=2.5, mc_ruin_prob=0.0)
    # 1. Ruin probability > 5% blocked
    ok_ruin, _ = evaluate_calibration_safety(
        BacktestMetrics(total_trades=40, profit_factor=1.25, max_drawdown_pct=2.0, mc_ruin_prob=0.08),
        champ, champion_trained=True,
    )
    assert ok_ruin is False

    # 2. Profit factor regression > 0.05 blocked
    ok_pf, _ = evaluate_calibration_safety(
        BacktestMetrics(total_trades=40, profit_factor=0.95, max_drawdown_pct=2.0, mc_ruin_prob=0.0),
        champ, champion_trained=True,
    )
    assert ok_pf is False

    # 3. Max DD regression blocked
    ok_dd, _ = evaluate_calibration_safety(
        BacktestMetrics(total_trades=40, profit_factor=1.12, max_drawdown_pct=6.5, mc_ruin_prob=0.0),
        champ, champion_trained=True, max_dd_cap=3.0,
    )
    assert ok_dd is False

    # 4. Non-regressing calibrated model passes
    ok_good, _ = evaluate_calibration_safety(
        BacktestMetrics(total_trades=40, profit_factor=1.14, max_drawdown_pct=2.6, mc_ruin_prob=0.0),
        champ, champion_trained=True, max_dd_cap=3.0,
    )
    assert ok_good is True


def test_unseen_validation_slice_avoids_champion_training_overlap() -> None:
    from backend.evolution.optimizer import PurgedWalkForwardOptimizer

    bars = [
        Bar(symbol="XAUUSD", timeframe="M1", timestamp=1_700_000_000 + i * 60, open=2650.0, high=2651.0, low=2649.0, close=2650.5)
        for i in range(250)
    ]
    champ_cutoff = bars[120].timestamp
    opt = PurgedWalkForwardOptimizer()
    sliced, strict = opt._unseen_validation_slice({"XAUUSD": bars}, champ_cutoff)
    assert strict is True
    # First 48 bars are indicator context; bar[48] is strictly after champ_cutoff
    assert sliced["XAUUSD"][48].timestamp > champ_cutoff


def test_mql5_bridge_commits_only_after_http_200_and_handles_3digit_gold() -> None:
    from pathlib import Path

    ea = Path("mql5/MaxTradingBridge.mq5").read_text(encoding="utf-8")
    assert "void CommitSyncDelivered()" in ea
    assert "if(code == 200) {\n      CommitSyncDelivered();" in ea or "if(code == 200) {\r\n      CommitSyncDelivered();" in ea
    # BuildSyncJson must stage g_pendingAckCount instead of clearing g_acks prematurely
    build_fn = ea.split("string BuildSyncJson() {", 1)[1].split("void ProcessResponse", 1)[0]
    assert "ArrayResize(g_acks, 0)" not in build_fn
    assert "g_pendingAckCount = nAcks;" in build_fn
    assert "EffectiveMaxSpreadPoints(" in ea
    assert "HardMaxSpreadPoints * 10.0" in ea
    # CLOSE, PARTIAL_CLOSE, and MODIFY must all ACK on missing ticket
    assert ea.count('"Ticket not found"') >= 3


def test_backtester_enforces_session_and_htf_filters_when_on(monkeypatch) -> None:
    cfg = TradingConfig()
    cfg.risk.max_spread_atr_ratio = 1.0
    cfg.risk.max_cost_to_risk_ratio = 1.0
    cfg.filters.block_breakout_in_ranging = False
    cfg.filters.trend_strategies_require_htf = False
    cfg.filters.session_mode = "on"
    cfg.filters.blocked_sessions = ["asia"]
    spec = DEFAULT_SPECS["XAUUSD"]

    # 2025-01-06 02:00 UTC (Asia session)
    asia_start = 1736128800
    bars = [
        Bar(
            symbol="XAUUSD", timeframe="M1", timestamp=asia_start + i * 60,
            open=2650.0, high=2651.0, low=2649.0, close=2650.0, volume=100, spread_points=10.0,
        )
        for i in range(80)
    ]

    def always_signal(self, sym, window, ind, regime, context=None):
        return [
            TradeSignal(
                symbol=sym, strategy_id="liquidity_sweep", side=Side.BUY,
                entry_price=2650.0, sl_price=2640.0, tp_price=2670.0,
                atr=1.0, confidence=0.9, regime=regime,
            )
        ]

    monkeypatch.setattr("backend.strategies.registry.StrategySuite.scan_all", always_signal)
    bt = CausalBacktester(slippage_points=0.0)
    _, blocked_trades, _ = bt.run({"XAUUSD": bars}, cfg, specs={"XAUUSD": spec})
    assert blocked_trades == []

    # Switching session_mode to off allows the exact same Asia bars to trigger
    cfg.filters.session_mode = "off"
    _, open_trades, _ = bt.run({"XAUUSD": bars}, cfg, specs={"XAUUSD": spec})
    assert len(open_trades) >= 1


def test_state_machine_pending_close_timeout_unblocks_missing_ticket() -> None:
    sm = IdempotentOrderStateMachine()
    now_ms = utc_now_ms()
    now_sec = now_ms // 1000
    cmd = OrderCommand(
        client_order_id="ord_timeout_1",
        action=OrderAction.OPEN,
        symbol="XAUUSD",
        side=Side.BUY,
        volume=0.10,
        sl=2640.0,
        tp=2660.0,
        expected_price=2650.0,
        expires_at_ms=now_ms + 3000,
    )
    sm.enqueue(cmd, strategy_id="micro_breakout", regime=MarketRegime.RANGING)
    sm.pop_commands_for_dispatch(now_ms)
    sm.process_acks([OrderAck(client_order_id="ord_timeout_1", status=OrderStatus.FILLED, ticket=555, fill_price=2650.0, timestamp_ms=now_ms)])
    pos = LivePosition(ticket=555, position_id=555, symbol="XAUUSD", side=Side.BUY, volume=0.10, open_price=2650.0, current_price=2652.0, profit=20.0)
    sm.reconcile_positions([pos], DEFAULT_SPECS, "v1.0", now_sec, broker_closes=[])

    # Disappeared from MT5: initially waits for broker_close
    _, closed_wait = sm.reconcile_positions([], DEFAULT_SPECS, "v1.0", now_sec + 10, broker_closes=[])
    assert closed_wait == []
    assert 555 in sm.active_positions

    # After MISSING_CLOSE_TIMEOUT_SEC with still no broker_close, falls back cleanly instead of sticking forever
    _, closed_fallback = sm.reconcile_positions(
        [], DEFAULT_SPECS, "v1.0", now_sec + 10 + sm.MISSING_CLOSE_TIMEOUT_SEC, broker_closes=[],
    )
    assert len(closed_fallback) == 1
    assert closed_fallback[0].broker_verified is False
    assert 555 not in sm.active_positions
