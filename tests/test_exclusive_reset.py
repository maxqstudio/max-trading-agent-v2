import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from backend.core.models import Bar, MarketRegime, Side, TradeRecord
from backend.storage.database import Database
from reset_exclusive_paper_data import reset_data


async def test_reset_keeps_bars_and_broker_history_but_removes_old_training(tmp_path):
    path=tmp_path/"agent.db"
    snapshots=tmp_path/"snapshots"
    snapshots.mkdir()
    (snapshots/"dl_v1.npz").write_bytes(b"old model")
    (snapshots/"ml_v1.pkl").write_bytes(b"old model")
    db=Database(path)
    await db.connect()
    await db.save_bars([Bar(symbol="EURUSD",timestamp=1,open=1.,high=1.,low=1.,close=1.)])
    for identifier,origin in (("real","MT5_REAL"),("sim","SIMULATOR"),("old","UNKNOWN"),("paper","PAPER")):
        await db.save_trade(TradeRecord(trade_id=identifier,execution_origin=origin,symbol="EURUSD",
            strategy_id="s",regime=MarketRegime.RANGING,side=Side.BUY,volume=.1,entry_price=1.,exit_price=1.,
            sl_price=.9,tp_price=1.1,open_time=1,close_time=2,pnl_money=1.,pnl_r=1.))
    await db.set_kv("paper_comparison_v1",{"old":"overlap"},1)
    await db.set_kv("bandit_state",{"old":"learning"},1)
    await db.set_kv("server_offset_sec",7200,1)
    await db.close()
    result=reset_data(path,snapshots)
    assert result["bars_retained"]==1
    assert result["broker_trades_retained"]==1
    assert result["unverified_legacy_archived"]==1
    assert {r["trade_id"] for r in json.loads((tmp_path/"preserved-legacy-history.json").read_text())}=={"old"}
    assert not list(snapshots.iterdir())
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT trade_id FROM trades").fetchall()==[("real",)]
        assert conn.execute("SELECT key FROM kv_state").fetchall()==[("server_offset_sec",)]
        assert conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]==0
    retry=reset_data(path,snapshots)
    assert retry["bars_hash"]==result["bars_hash"]
    assert retry["broker_trades_retained"]==1
    assert json.loads((tmp_path/"preserved-legacy-history.json").read_text())
