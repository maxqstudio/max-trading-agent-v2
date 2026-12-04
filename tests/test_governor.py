from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.routes import create_app
from backend.core.config import EnvSettings, GovernorConfig, TradingConfig, load_trading_config
from backend.core.models import MarketRegime, Side, TradeSignal
from backend.engine.governor import StatisticalGovernor
from backend.engine.orchestrator import TradingOrchestrator
from backend.llm.router import LLMRouter
from backend.storage.database import Database


def test_governor_demotes_bleeding_strategy_and_recovers_via_shadow_probation() -> None:
    cfg = GovernorConfig(
        enabled=True,
        min_trades_demote=10,
        demote_pf_below=0.85,
        min_trades_promote=10,
        promote_pf_above=1.10,
        promote_exp_above=0.05,
        cooldown_hours=1,
        probation_trades=4,
        probation_risk_mult=0.5,
    )
    gov = StatisticalGovernor(cfg, ["tick_imbalance", "micro_breakout"])
    t0 = 1_700_000_000

    # Feed 10 losing trades -> should demote tick_imbalance to SHADOW_ONLY
    ev = None
    for i in range(10):
        ev = gov.record_trade("tick_imbalance", -1.0 if i % 3 != 0 else 0.5, t0 + i * 60)
    assert ev is not None and ev["new_state"] == "SHADOW_ONLY"
    ok, code, _ = gov.allow_main_entry("tick_imbalance")
    assert ok is False and code == "GOVERNOR_SHADOW_ONLY"
    assert gov.risk_multiplier("tick_imbalance") == 0.0
    assert gov.allow_main_entry("micro_breakout")[0] is True

    # Virtual shadow tracking resolves SL/TP while SHADOW_ONLY
    sig = TradeSignal(
        symbol="XAUUSD",
        strategy_id="tick_imbalance",
        side=Side.BUY,
        entry_price=2650.0,
        sl_price=2640.0,
        tp_price=2670.0,
        atr=2.0,
        confidence=0.8,
        regime=MarketRegime.TRENDING_BULL,
    )
    gov.track_shadow_signal(sig, 2650.0, t0 + 1000)
    assert len(gov._virtual_open) == 1
    gov.step_virtual_shadow("XAUUSD", bid=2671.0, ask=2671.2, now_sec=t0 + 1100)
    assert len(gov._virtual_open) == 0
    assert len(gov.records["tick_imbalance"].shadow_rs) == 1

    # During cooldown (<1h), even winning shadow trades must NOT promote yet
    for i in range(9):
        gov.record_trade("tick_imbalance", 1.2, t0 + 1200 + i * 60, is_shadow_only=True)
    assert gov.records["tick_imbalance"].state == "SHADOW_ONLY"

    # After cooldown (>1h), next winning shadow trade promotes to PROBATION (50% risk)
    ev2 = gov.record_trade("tick_imbalance", 1.2, t0 + 6000, is_shadow_only=True)
    assert ev2 is not None and ev2["new_state"] == "PROBATION"
    assert gov.risk_multiplier("tick_imbalance") == 0.5

    # Completing 4 winning probation trades graduates back to ACTIVE (100% risk)
    ev3 = None
    for i in range(4):
        ev3 = gov.record_trade("tick_imbalance", 1.0, t0 + 7000 + i * 60)
    assert ev3 is not None and ev3["new_state"] == "ACTIVE"
    assert gov.risk_multiplier("tick_imbalance") == 1.0


def test_governor_account_dd_throttle_and_recovery() -> None:
    gov = StatisticalGovernor(
        GovernorConfig(throttle_dd_pct=3.0, shadow_watch_dd_pct=6.0, throttle_recover_dd_pct=1.5),
        ["micro_breakout"],
    )
    assert gov.risk_multiplier("micro_breakout") == 1.0

    ev1 = gov.update_account_dd(3.5, 1000)
    assert ev1 is not None and ev1["new_state"] == "THROTTLED"
    assert gov.risk_multiplier("micro_breakout") == 0.5

    ev2 = gov.update_account_dd(6.2, 2000)
    assert ev2 is not None and ev2["new_state"] == "SHADOW_WATCH"
    assert gov.allow_main_entry("micro_breakout")[0] is False

    ev3 = gov.update_account_dd(1.2, 3000)
    assert ev3 is not None and ev3["new_state"] == "NORMAL"
    assert gov.risk_multiplier("micro_breakout") == 1.0


def test_governor_api_oos_eval_override_and_persistence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    ctrl = "g" * 32
    cfg = load_trading_config(Path(__file__).resolve().parent.parent / "config" / "default.yaml", local_path=None)
    cfg.app.database_path = str(tmp_path / "gov.db")
    cfg.app.snapshots_dir = str(tmp_path / "snaps")
    cfg.app.kill_switch_path = str(tmp_path / "kill.json")
    env = EnvSettings(bridge_auth_token="b" * 32, control_api_token=ctrl, _env_file=None)
    orch = TradingOrchestrator(cfg, env, Database(cfg.app.database_path), llm_router=LLMRouter(resolved=[]))
    orch.last_research_audit = {
        "oos_backtest": {
            "by_strategy": [
                {"group": "micro_breakout", "total_trades": 110, "win_rate": 0.56, "profit_factor": 1.38, "expectancy_r": 0.17, "max_drawdown_pct": 2.3},
                {"group": "tick_imbalance", "total_trades": 180, "win_rate": 0.50, "profit_factor": 0.75, "expectancy_r": -0.13, "max_drawdown_pct": 16.9},
            ]
        }
    }
    app = create_app(orch)
    with TestClient(app, headers={"X-Control-Token": ctrl}) as c:
        c.portal.call(orch.db.connect)
        r = c.post("/api/governor/evaluate-oos")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["transitions"] == 1
        by_id = {row["strategy_id"]: row for row in body["governor"]["strategies"]}
        assert by_id["tick_imbalance"]["state"] == "SHADOW_ONLY"
        assert by_id["micro_breakout"]["state"] == "ACTIVE"

        # Manual override back to ACTIVE
        r2 = c.post("/api/governor/strategy/tick_imbalance/state", json={"state": "ACTIVE"})
        assert r2.status_code == 200
        assert next(x for x in r2.json()["strategies"] if x["strategy_id"] == "tick_imbalance")["state"] == "ACTIVE"

        # Config update persists to local.yaml
        r3 = c.put("/api/governor/config", json={"cooldown_hours": 72, "demote_pf_below": 0.80})
        assert r3.status_code == 200
        assert r3.json()["config"]["cooldown_hours"] == 72
        assert "cooldown_hours: 72" in (tmp_path / "config" / "local.yaml").read_text()


def test_governor_auto_evaluates_unseen_oos_audit_on_startup_once(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    from backend.core.models import utc_now_ms

    monkeypatch.chdir(tmp_path)
    cfg = load_trading_config(Path(__file__).resolve().parent.parent / "config" / "default.yaml", local_path=None)
    cfg.app.database_path = str(tmp_path / "boot_gov.db")
    cfg.app.snapshots_dir = str(tmp_path / "snaps")
    cfg.app.kill_switch_path = str(tmp_path / "kill.json")
    env = EnvSettings(bridge_auth_token="b" * 32, control_api_token="c" * 32, _env_file=None)
    db = Database(cfg.app.database_path)

    async def _run() -> None:
        await db.connect()
        try:
            await db.set_kv(
                "last_research_audit",
                {
                    "generated_utc": "2026-12-01 15:21:14 UTC",
                    "oos_backtest": {
                        "by_strategy": [
                            {"group": "tick_imbalance", "total_trades": 180, "win_rate": 0.40, "profit_factor": 0.67, "expectancy_r": -0.21, "max_drawdown_pct": 25.0},
                        ]
                    },
                },
                utc_now_ms(),
            )
            orch1 = TradingOrchestrator(cfg, env, db, llm_router=LLMRouter(resolved=[]))
            await orch1.initialize_from_storage()
            assert orch1.governor.records["tick_imbalance"].state == "SHADOW_ONLY"
            assert orch1.governor.last_oos_audit_utc == "2026-12-01 15:21:14 UTC"

            # Manual override back to ACTIVE must survive next restart for the same audit_utc
            orch1.governor.force_strategy_state("tick_imbalance", "ACTIVE")
            await orch1._save_governor()

            orch2 = TradingOrchestrator(cfg, env, db, llm_router=LLMRouter(resolved=[]))
            await orch2.initialize_from_storage()
            assert orch2.governor.records["tick_imbalance"].state == "ACTIVE"
        finally:
            await db.close()

    asyncio.run(_run())


def test_governor_shadow_only_never_steals_active_slot_and_uses_profit_lock(tmp_path: Path) -> None:
    import asyncio
    from types import SimpleNamespace
    from backend.core.models import Bar, DLPrediction, TickSnapshot
    from backend.engine.exit_policy import ProfitLock
    from backend.engine.paper_cohorts import scan_cohorts
    from backend.features.indicators import compute_indicator_snapshot

    cfg = TradingConfig()
    cfg.app.database_path = str(tmp_path / "slot.db")
    cfg.app.snapshots_dir = str(tmp_path / "snaps")
    cfg.app.kill_switch_path = str(tmp_path / "kill.json")
    cfg.shields.news_blackout_enabled = False
    cfg.shields.rollover_blackout_enabled = False
    cfg.shields.friday_flatten_enabled = False
    cfg.risk.max_cost_to_risk_ratio = 0.5
    cfg.filters.block_breakout_in_ranging = False
    db = Database(cfg.app.database_path)
    orch = TradingOrchestrator(cfg, EnvSettings(_env_file=None), db, llm_router=LLMRouter(resolved=[]))
    orch.ticks["XAUUSD"] = TickSnapshot(symbol="XAUUSD", bid=2650.0, ask=2650.1, spread_points=10)
    orch.governor.force_strategy_state("tick_imbalance", "SHADOW_ONLY", now_sec=1_700_000_000)

    bars = [Bar(symbol="XAUUSD", timestamp=1736150400 + i * 60, open=2650.0, high=2651.0, low=2649.0, close=2650.0) for i in range(80)]
    assess = SimpleNamespace(regime=MarketRegime.TRENDING_BULL, indicators=compute_indicator_snapshot(bars))
    shadow_sig = TradeSignal(
        symbol="XAUUSD", strategy_id="tick_imbalance", side=Side.BUY,
        entry_price=2650.1, sl_price=2640.1, tp_price=2670.1, atr=2.0, confidence=0.95, regime=MarketRegime.TRENDING_BULL,
    )
    active_sig = TradeSignal(
        symbol="XAUUSD", strategy_id="ema_vwap_pullback", side=Side.BUY,
        entry_price=2650.1, sl_price=2640.1, tp_price=2670.1, atr=2.0, confidence=0.60, regime=MarketRegime.TRENDING_BULL,
    )

    async def _run() -> None:
        await db.connect()
        try:
            await scan_cohorts(
                orch, "XAUUSD", signals=[shadow_sig, active_sig], bars=bars, assess=assess,
                spec=orch.specs["XAUUSD"], dl=DLPrediction(prob_up=0.7, prob_down=0.2, prob_flat=0.1),
                spread_pts=10.0, htf=(1, 1), ichi=2, previous_day=None,
            )
            # Active strategy wins the paper slot even though SHADOW_ONLY signal had higher raw confidence
            positions = orch.paper_snapshot()["positions"]
            assert len(positions) == 1
            assert positions[0]["strategy_id"] == "ema_vwap_pullback"
            # SHADOW_ONLY strategy is simultaneously tracked in virtual recovery
            assert "XAUUSD:tick_imbalance" in orch.governor._virtual_open

            # Virtual shadow must apply ProfitLock (BE at +0.85R -> +0.08R offset)
            lock = ProfitLock(be_at_r=0.85, be_offset_r=0.08, trail_start_r=1.25, trail_dist_r=0.55)
            orch.governor.step_virtual_shadow("XAUUSD", bid=2660.1, ask=2660.2, now_sec=1_700_000_120, exit_policy=lock)
            vt = orch.governor._virtual_open["XAUUSD:tick_imbalance"]
            assert vt.sl > vt.entry_price
            # Retracing back to breakeven lock closes at positive R (not -1.0R SL)
            orch.governor.step_virtual_shadow("XAUUSD", bid=2650.2, ask=2650.3, now_sec=1_700_000_180, exit_policy=lock)
            assert "XAUUSD:tick_imbalance" not in orch.governor._virtual_open
            assert orch.governor.records["tick_imbalance"].shadow_rs[-1] > 0.0
        finally:
            await orch.stop_background_tasks()
            await db.close()

    asyncio.run(_run())


def test_governor_peak_equity_persists_without_midnight_reset() -> None:
    gov = StatisticalGovernor(
        GovernorConfig(throttle_dd_pct=3.0, shadow_watch_dd_pct=6.0, throttle_recover_dd_pct=1.5),
        ["ema_vwap_pullback"],
    )
    gov.update_account_equity(10000.0, 1000, baseline_equity=10000.0)
    ev = gov.update_account_equity(9650.0, 2000, baseline_equity=10000.0)
    assert ev is not None and ev["new_state"] == "THROTTLED"
    assert gov.peak_equity == 10000.0
    # Simulated next day with still unrecovered equity (9660) MUST remain THROTTLED
    assert gov.update_account_equity(9660.0, 90000, baseline_equity=10000.0) is None
    assert gov.account_state == "THROTTLED"
    assert gov.account_dd_pct == 3.4
    # Only recovers when equity climbs back within <= 1.5% of true peak (9880 -> 1.2% DD)
    rec_ev = gov.update_account_equity(9880.0, 95000, baseline_equity=10000.0)
    assert rec_ev is not None and rec_ev["new_state"] == "NORMAL"
