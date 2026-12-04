from __future__ import annotations

from datetime import datetime, timezone

import pytest

from backend.core.config import EnvSettings, TradingConfig
from backend.core.models import MarketRegime, Side, TickSnapshot
from backend.engine.orchestrator import ShadowPosition, TradingOrchestrator
from backend.llm.router import LLMRouter
from backend.storage.database import Database


def _make_pos(version: str, open_ts: int, mae_r: float = 0.0) -> ShadowPosition:
    return ShadowPosition(
        symbol="XAUUSD",
        strategy_id="micro_breakout",
        regime=MarketRegime.TRENDING_BULL,
        side=Side.BUY,
        entry_price=3600.0,
        sl=3590.0,
        tp=3620.0,
        risk_dist=10.0,
        open_time=open_ts,
        ml_conf=0.60,
        dl_conf=0.60,
        spread_pts=10.0,
        version_id=version,
        volume=0.05,
        initial_volume=0.05,
        mae_r=mae_r,
    )


@pytest.mark.asyncio
async def test_friday_pre_flatten_be_and_forced_flatten_on_tick(tmp_path):
    cfg = TradingConfig()
    cfg.app.database_path = str(tmp_path / "fri.db")
    cfg.app.snapshots_dir = str(tmp_path / "snaps")
    cfg.app.kill_switch_path = str(tmp_path / "kill.json")
    cfg.shields.friday_flatten_enabled = True
    cfg.shields.friday_flatten_utc = "20:45"

    db = Database(cfg.app.database_path)
    orch = TradingOrchestrator(cfg, EnvSettings(_env_file=None), db, llm_router=LLMRouter(resolved=[]))
    await db.connect()
    try:
        open_ts = int(datetime(2026, 12, 4, 19, 0, tzinfo=timezone.utc).timestamp())
        # full = clean winning trade (mae=0), veto = recovering trade (mae=-0.30R)
        orch.paper_books["full"].positions["XAUUSD"] = _make_pos("PAPER-FULL-V2-FULL", open_ts, mae_r=0.0)
        orch.paper_books["veto"].positions["XAUUSD"] = _make_pos("PAPER-FULL-V2-VETO", open_ts, mae_r=-0.30)

        tick = TickSnapshot(symbol="XAUUSD", bid=3604.0, ask=3604.1, spread_points=10.0)
        orch.ticks["XAUUSD"] = tick

        # 19:44 UTC (before 1-hour BE window): neither moves SL nor closes
        before_be = int(datetime(2026, 12, 4, 19, 44, tzinfo=timezone.utc).timestamp())
        await orch._update_paper_positions_on_tick(tick, before_be)
        assert orch.paper_books["full"].positions["XAUUSD"].sl == 3590.0
        assert "XAUUSD" in orch.paper_books["veto"].positions

        # 19:50 UTC (inside 1-hour pre-flatten BE window):
        # - full (clean profit) locks SL at BE (> 3600.0) and stays open for TP
        # - veto (recovering from -0.30R drawdown) exits immediately at BE
        in_be_win = int(datetime(2026, 12, 4, 19, 50, tzinfo=timezone.utc).timestamp())
        await orch._update_paper_positions_on_tick(tick, in_be_win)
        assert orch.paper_books["full"].positions["XAUUSD"].sl >= 3600.1
        assert "XAUUSD" not in orch.paper_books["veto"].positions

        # 20:45 UTC (flatten window): remaining full position flattens immediately on tick
        at_flat = int(datetime(2026, 12, 4, 20, 45, tzinfo=timezone.utc).timestamp())
        await orch._update_paper_positions_on_tick(tick, at_flat)
        assert "XAUUSD" not in orch.paper_books["full"].positions

        trades = {t.version_id: t for t in await db.list_trades()}
        assert trades["PAPER-FULL-V2-VETO"].exit_reason == "FRIDAY_PRE_FLATTEN_BE"
        assert trades["PAPER-FULL-V2-FULL"].exit_reason == "FRIDAY_CLOSE_FLATTEN"
    finally:
        await orch.stop_background_tasks()
        await db.close()
