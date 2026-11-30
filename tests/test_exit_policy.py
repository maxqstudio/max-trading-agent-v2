"""Profit lock and the paper comparison books."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from backend.core.config import EnvSettings, load_trading_config
from backend.core.models import MarketRegime, Side, TickSnapshot, utc_now_ms
from backend.engine.exit_policy import ProfitLock, evaluate
from backend.engine.orchestrator import PAPER_BOOKS, TradingOrchestrator
from backend.llm.router import LLMRouter
from backend.storage.database import Database


def ev(policy, peak, price, sl=95.0, side=Side.BUY, spread=0.0):
    return evaluate(policy, side=side, entry=100.0, risk=5.0, price=price, peak_r=peak, sl=sl, spread_px=spread)


def test_profit_lock_holds_below_trigger_then_breakeven_then_trails():
    pl = ProfitLock(be_at_r=0.5, be_offset_r=0.05, trail_start_r=1.0, trail_dist_r=0.5)
    assert ev(pl, 0.4, 102.0) == ("HOLD", 95.0)
    act, sl = ev(pl, 0.5, 102.5)
    assert act == "MOVE_SL" and abs(sl - 100.25) < 1e-9  # BE + 0.05R
    act, sl = ev(pl, 1.6, 108.0, sl=100.25)
    assert act == "MOVE_SL" and abs(sl - 105.5) < 1e-9  # peak 1.6R - 0.5R = 1.1R
    assert ev(pl, 1.6, 108.0, sl=106.0)[0] == "HOLD"  # never loosens


def test_profit_lock_sell_side_and_spread_cost():
    pl = ProfitLock()
    act, sl = ev(pl, 0.6, 97.0, sl=105.0, side=Side.SELL, spread=0.5)
    assert act == "MOVE_SL" and abs(sl - (100.0 - 0.25 - 0.5)) < 1e-9




def test_lower_cohorts_share_fixed_profit_lock(tmp_path: Path):
    cfg = load_trading_config(local_path=None)
    cfg.app.database_path = str(tmp_path / "b.db")
    cfg.app.snapshots_dir = str(tmp_path / "s")
    cfg.app.kill_switch_path = str(tmp_path / "k.json")
    env = EnvSettings(bridge_auth_token="b" * 32, control_api_token="c" * 32, _env_file=None)
    db = Database(cfg.app.database_path)
    orch = TradingOrchestrator(cfg, env, db, llm_router=LLMRouter(resolved=[]))

    def tk(bid):
        return TickSnapshot(symbol="XAUUSD", bid=bid, ask=bid + 0.1, spread_points=10, timestamp_ms=utc_now_ms())

    async def run():
        await db.connect()
        try:
            await orch.initialize_from_storage()
            orch.ticks["XAUUSD"] = tk(2650.0)
            await orch._open_paper_position(
                "XAUUSD", SimpleNamespace(side=Side.BUY, strategy_id="s", atr=1.0),
                SimpleNamespace(volume=0.1, adjusted_sl=2645.1, adjusted_tp=2660.1),
                SimpleNamespace(regime=MarketRegime.RANGING), orch.specs["XAUUSD"], 0.6, 0.6, 10.0, books=("raw", "ml"),
            )
            now = int(utc_now_ms() // 1000)
            await orch._update_paper_positions_on_tick(tk(2650.1), now)  # gross $0, net -$0.70: hold
            assert len(orch.paper_books["ml"].positions) == 1
            for bid in (2653.0, 2654.5, 2651.0):  # +0.58R, +0.88R, then back down
                await orch._update_paper_positions_on_tick(tk(bid), now)
            return orch.paper_snapshot()
        finally:
            await db.close()

    snap = asyncio.run(run())
    for name in ("raw", "ml"):
        pos = snap["books"][name]["positions"][0]
        assert pos["sl"] >= 2650.1
    assert snap["books"]["raw"]["positions"][0]["entry_price"] == snap["books"]["ml"]["positions"][0]["entry_price"]



def test_summarize_stats():
    from backend.api.paper_routes import summarize
    from backend.core.models import TradeRecord

    def tr(pnl, mfe, t):
        return TradeRecord(symbol="X", strategy_id="s", regime=MarketRegime.RANGING, side=Side.BUY, volume=0.1,
                           entry_price=1, exit_price=1, sl_price=1, tp_price=1, open_time=t, close_time=t,
                           pnl_money=pnl, pnl_r=pnl / 50, mfe_r=mfe)

    s = summarize([tr(100, 2, 1), tr(-50, 0.6, 2), tr(-50, 0.1, 3), tr(80, 1.5, 4)], 10000)
    assert s["trades"] == 4 and s["win_rate"] == 50.0 and s["profit_factor"] == 1.8
    assert s["losers_after_half_r"] == 1 and s["net_pnl"] == 80
    assert 0 < s["max_dd_pct"] < 1.0


