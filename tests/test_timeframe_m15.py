from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.routes import create_app
from backend.core.config import EnvSettings, TradingConfig, load_trading_config
from backend.core.models import Bar, TickSnapshot
from backend.engine.orchestrator import TradingOrchestrator
from backend.evolution.backtester import CausalBacktester
from backend.features.timeframe import htf_group_bars, infer_bar_minutes, resample_m1_bars, timeframe_profile
from backend.llm.router import LLMRouter
from backend.storage.database import Database


def _make_m1_bars(n_minutes: int, start_ts: int = 1736150400) -> list[Bar]:
    bars: list[Bar] = []
    px = 2650.0
    for i in range(n_minutes):
        px += 0.15 if (i % 7) < 4 else -0.10
        bars.append(
            Bar(
                symbol="XAUUSD",
                timeframe="M1",
                timestamp=start_ts + i * 60,
                open=round(px - 0.1, 2),
                high=round(px + 0.5, 2),
                low=round(px - 0.5, 2),
                close=round(px, 2),
                volume=100 + (i % 20),
                spread_points=12.0,
            )
        )
    return bars


def test_resample_m1_bars_emits_only_completed_m15_candles_and_scales_htf() -> None:
    # start_ts = 1736150400 is aligned on 15m (divisible by 900)
    # 15*3 + 5 = 50 minutes -> 3 complete M15 bars; the 4th (partial 5-min bucket) is held back
    m1 = _make_m1_bars(50)
    m15 = resample_m1_bars(m1, "M15")
    assert len(m15) == 3
    assert all(b.timeframe == "M15" for b in m15)
    assert infer_bar_minutes(m15) == 15
    assert htf_group_bars("M15") == (4, 16)
    assert htf_group_bars("M5") == (3, 12)
    assert htf_group_bars("M1") == (15, 60)

    # Reaching minute 59 completes the 4th M15 candle (4 * 15 = 60 minutes)
    m1_full = _make_m1_bars(60)
    m15_full = resample_m1_bars(m1_full, "M15")
    assert len(m15_full) == 4


def test_m15_profile_uses_lower_trade_and_setup_thresholds_than_m1() -> None:
    p1 = timeframe_profile("M1")
    p15 = timeframe_profile("M15")
    assert p15["min_train_setups"] < p1["min_train_setups"]
    assert p15["min_oos_setups"] < p1["min_oos_setups"]
    assert p15["min_oos_warn_setups"] < p1["min_oos_warn_setups"]
    assert p15["gov_min_demote"] < p1["gov_min_demote"]
    assert p15["gov_min_promote"] < p1["gov_min_promote"]
    assert p15["gov_probation_trades"] < p1["gov_probation_trades"]
    assert p15["filter_min_samples"] < p1["filter_min_samples"]
    assert p15["min_unseen_val_bars"] > p1["min_unseen_val_bars"]


def test_orchestrator_m15_scans_once_per_completed_m15_candle(tmp_path: Path, monkeypatch) -> None:
    cfg = TradingConfig()
    cfg.instruments.primary_timeframe = "M15"
    cfg.instruments.entry_symbols = ["XAUUSD"]
    cfg.app.database_path = str(tmp_path / "m15.db")
    cfg.app.snapshots_dir = str(tmp_path / "snaps")
    cfg.app.kill_switch_path = str(tmp_path / "kill.json")
    cfg.shields.news_blackout_enabled = False
    cfg.shields.rollover_blackout_enabled = False
    cfg.shields.friday_flatten_enabled = False

    db = Database(cfg.app.database_path)
    orch = TradingOrchestrator(cfg, EnvSettings(_env_file=None), db, llm_router=LLMRouter(resolved=[]))
    orch.ticks["XAUUSD"] = TickSnapshot(symbol="XAUUSD", bid=2650.0, ask=2650.1, spread_points=10)

    # Preload 44 complete M15 candles = 660 M1 bars
    seed_m1 = _make_m1_bars(660)
    orch.bars["XAUUSD"].extend(seed_m1)

    scan_calls: list[int] = []
    orig_scan = orch.suite.scan_all

    def spy_scan(sym, window, ind, regime, context=None):
        scan_calls.append(window[-1].timestamp)
        return orig_scan(sym, window, ind, regime, context=context)

    monkeypatch.setattr(orch.suite, "scan_all", spy_scan)

    async def _run() -> None:
        await db.connect()
        try:
            # Minute 660 opens a new M15 bucket -> 44th M15 was already closed; 45th not complete yet
            next_bars = _make_m1_bars(16, start_ts=seed_m1[-1].timestamp + 60)
            # First bar completes nothing new except triggering initial evaluation of bar #44 once
            await orch._evaluate_symbol_on_bar_close(next_bars[0], next_bars[0].timestamp)
            first_count = len(scan_calls)
            assert first_count == 1
            # Minutes 1..13 of the new M15 bucket MUST NOT re-scan entries
            for b in next_bars[1:14]:
                orch.bars["XAUUSD"].append(b)
                await orch._evaluate_symbol_on_bar_close(b, b.timestamp)
            assert len(scan_calls) == 1
            # Minute 14 closes the 45th M15 candle -> scans once!
            orch.bars["XAUUSD"].append(next_bars[14])
            await orch._evaluate_symbol_on_bar_close(next_bars[14], next_bars[14].timestamp)
            assert len(scan_calls) == 2
            assert scan_calls[1] > scan_calls[0]
        finally:
            await orch.stop_background_tasks()
            await db.close()

    asyncio.run(_run())


def test_setup_instruments_switches_timeframe_and_applies_scaled_thresholds(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    ctrl = "t" * 32
    cfg = load_trading_config(Path(__file__).resolve().parent.parent / "config" / "default.yaml", local_path=None)
    cfg.app.database_path = str(tmp_path / "tf.db")
    cfg.app.snapshots_dir = str(tmp_path / "snaps")
    cfg.app.kill_switch_path = str(tmp_path / "kill.json")
    env = EnvSettings(bridge_auth_token="b" * 32, control_api_token=ctrl, _env_file=None)
    orch = TradingOrchestrator(cfg, env, Database(cfg.app.database_path), llm_router=LLMRouter(resolved=[]))
    app = create_app(orch)

    with TestClient(app, headers={"X-Control-Token": ctrl}) as c:
        c.portal.call(orch.db.connect)
        r = c.put("/api/setup/instruments", json={"primary_timeframe": "M15", "entry_symbols": ["XAUUSD"]})
        assert r.status_code == 200, r.text
        assert orch.config.instruments.primary_timeframe == "M15"
        p15 = timeframe_profile("M15")
        assert orch.config.governor.min_trades_demote == p15["gov_min_demote"]
        assert orch.config.governor.min_trades_promote == p15["gov_min_promote"]
        assert orch.config.filters.min_samples == p15["filter_min_samples"]
        assert orch.config.evolution.oos_min_trades == p15["oos_min_trades"]
        assert orch.config.paper.max_hold_min == p15["max_hold_min"]
        assert "primary_timeframe: M15" in (tmp_path / "config" / "local.yaml").read_text()

        # Verify backtester accepts M15 resampled bars cleanly
        bt = CausalBacktester(slippage_points=0.0)
        m15 = resample_m1_bars(_make_m1_bars(15 * 100), "M15")
        metrics, _, _ = bt.run({"XAUUSD": m15}, orch.config)
        assert metrics is not None
