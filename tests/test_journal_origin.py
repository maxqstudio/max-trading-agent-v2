import pytest

from backend.core.models import MarketRegime, Side, TradeRecord
from backend.storage.database import Database


def trade(identifier, **changes):
    return TradeRecord(trade_id=identifier,symbol="XAUUSD",strategy_id="micro_breakout",
        regime=MarketRegime.RANGING,side=Side.BUY,volume=.1,entry_price=100.,exit_price=101.,
        sl_price=99.,tp_price=102.,open_time=1,close_time=2,pnl_money=1.,pnl_r=1.,**changes)


@pytest.mark.asyncio
async def test_trade_origin_survives_database_restart_and_live_filter(tmp_path):
    db=Database(tmp_path/"origin.db")
    await db.connect()
    try:
        for name,origin in (("legacy","UNKNOWN"),("sim","SIMULATOR"),("demo","MT5_DEMO"),("real","MT5_REAL")):
            await db.save_trade(trade(name,execution_origin=origin))
        await db.close()
        await db.connect()
        records={t.trade_id:t.execution_origin for t in await db.list_trades()}
        assert records=={"legacy":"UNKNOWN","sim":"SIMULATOR","demo":"MT5_DEMO","real":"MT5_REAL"}
        broker=await db.list_trades(execution_origins=["MT5_DEMO","MT5_REAL"])
        assert {t.trade_id for t in broker} == {"demo","real"}
    finally:
        await db.close()


def test_unknown_legacy_ticket_is_not_labeled_mt5():
    from backend.api.paper_routes import journal_mode_label
    assert journal_mode_label(trade("legacy",ticket=884021,version_id="v1.0")) == "Legacy / unverified"
    assert journal_mode_label(trade("sim",execution_origin="SIMULATOR")) == "Simulator"
    assert journal_mode_label(trade("demo",execution_origin="MT5_DEMO")) == "MT5 Demo"
    assert journal_mode_label(trade("paper",version_id="PAPER-FULL-V2-FULL")) == "Full Entry"


@pytest.mark.asyncio
async def test_origin_migration_keeps_legacy_rows_without_guessing_source(tmp_path):
    import sqlite3
    path=tmp_path/"legacy.db"
    db=Database(path)
    await db.connect()
    await db.save_trade(trade("old",ticket=884021))
    await db.close()
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE trades DROP COLUMN execution_origin")
    await db.connect()
    try:
        retained=await db.list_trades()
        assert len(retained)==1 and retained[0].trade_id=="old"
        assert retained[0].ticket==884021 and retained[0].execution_origin=="UNKNOWN"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_journal_labels_and_broker_metrics_use_actual_origin(tmp_path):
    import httpx
    from backend.api.routes import create_app
    from backend.core.config import TradingConfig, EnvSettings
    from backend.engine.orchestrator import TradingOrchestrator
    from backend.llm.router import LLMRouter
    cfg=TradingConfig()
    cfg.app.database_path=str(tmp_path/"api.db")
    cfg.app.snapshots_dir=str(tmp_path/"snapshots")
    cfg.app.kill_switch_path=str(tmp_path/"kill.json")
    token="c"*32
    db=Database(cfg.app.database_path)
    orch=TradingOrchestrator(cfg,EnvSettings(_env_file=None,control_api_token=token),db,llm_router=LLMRouter(resolved=[]))
    await db.connect()
    try:
        for record in (trade("old",ticket=884021),trade("sim",execution_origin="SIMULATOR"),
                       trade("paper",version_id="PAPER-FULL-V2-FULL",execution_origin="PAPER"),
                       trade("demo",execution_origin="MT5_DEMO")):
            await db.save_trade(record)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(orch)),base_url="http://test",
                                     headers={"X-Control-Token":token}) as client:
            rows=(await client.get("/api/journal")).json()["trades"]
            labels={r["trade_id"]:r["mode_label"] for r in rows}
            assert labels=={"old":"Legacy / unverified","sim":"Simulator","paper":"Full Entry","demo":"MT5 Demo"}
            raw=next(r for r in rows if r["trade_id"]=="paper")
            assert raw["paper_components"]=={"ml":True,"dl":True}
            live=(await client.get("/api/journal?mode=LIVE")).json()["trades"]
            assert [r["trade_id"] for r in live]==["demo"]
            comparison=(await client.get("/api/paper/compare")).json()
            assert next(r for r in comparison["rows"] if r["book"]=="mt5")["trades"]==1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_old_modes_remain_archived_and_new_comparison_has_two_modes(tmp_path):
    import httpx
    from backend.api.routes import create_app
    from backend.api.paper_routes import journal_mode_label
    from test_paper_cohorts import setup
    orch,db=setup(tmp_path)
    orch.env.control_api_token="c"*32
    await db.connect()
    try:
        old=trade("old",version_id="PAPER-EXCLUSIVE-V1-ML_DL_RL1",execution_origin="PAPER")
        await db.save_trade(old)
        assert journal_mode_label(old)=="Archived paper"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(orch)),base_url="http://test",headers={"X-Control-Token":"c"*32}) as client:
            rows=(await client.get("/api/paper/compare")).json()["rows"]
            assert [row["book"] for row in rows]==["full","veto","mt5"]
            assert all(row["trades"]==0 for row in rows)
        assert len(await db.list_trades())==1
    finally:await db.close()
