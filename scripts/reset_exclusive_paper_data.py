"""Owner-authorized cleanup for exclusive paper classification; keeps market bars and broker history."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import sqlite3


def bar_digest(conn):
    digest=hashlib.sha256()
    count=0
    for row in conn.execute("SELECT * FROM bars ORDER BY symbol,timeframe,timestamp"):
        digest.update(json.dumps(tuple(row),separators=(",",":")).encode())
        count+=1
    return count,digest.hexdigest()


def reset_data(database, snapshots, *, archive=None):
    database=Path(database).resolve(strict=True)
    snapshots=Path(snapshots).resolve()
    if not snapshots.is_relative_to(database.parent):
        raise ValueError("Model directory must stay inside this database's data directory")
    archive=Path(archive or database.with_name("preserved-legacy-history.json")).resolve()
    if archive==database or not archive.is_relative_to(database.parent):
        raise ValueError("Legacy archive must be separate and inside the data directory")
    conn=sqlite3.connect(database)
    conn.row_factory=sqlite3.Row
    try:
        before=bar_digest(conn)
        tables={r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        columns={r[1] for r in conn.execute("PRAGMA table_info(trades)")}
        origin="execution_origin" if "execution_origin" in columns else "'UNKNOWN'"
        broker_rows=[dict(r) for r in conn.execute(f"SELECT * FROM trades WHERE {origin} IN ('MT5_DEMO','MT5_REAL') ORDER BY trade_id")]
        legacy=[dict(r) for r in conn.execute(f"SELECT * FROM trades WHERE {origin}='UNKNOWN' AND is_shadow=0 AND version_id NOT LIKE 'PAPER%'")]
        if legacy:
            preserved=json.loads(archive.read_text(encoding="utf-8")) if archive.exists() else []
            by_id={r["trade_id"]:r for r in preserved}
            by_id.update({r["trade_id"]:r for r in legacy})
            temp=archive.with_suffix(".tmp")
            temp.write_text(json.dumps(list(by_id.values()),indent=2)+"\n",encoding="utf-8")
            temp.replace(archive)
        removed={}
        with conn:
            removed["trades"]=conn.execute(f"DELETE FROM trades WHERE {origin} NOT IN ('MT5_DEMO','MT5_REAL')").rowcount
            for table in ("experiences","experience_lineage","learning_datasets","snapshots","challengers","reflections","decisions"):
                if table in tables:
                    removed[table]=conn.execute(f"DELETE FROM {table}").rowcount
            removed["learning_state"]=conn.execute("DELETE FROM kv_state WHERE key NOT IN ('server_offset_sec','mt5_tracking')").rowcount
            if bar_digest(conn)!=before:
                raise RuntimeError("Market bar preservation check failed")
            retained=[dict(r) for r in conn.execute("SELECT * FROM trades ORDER BY trade_id")]
            if retained!=broker_rows:
                raise RuntimeError("Broker history preservation check failed")
        models=[]
        if snapshots.exists():
            for candidate in snapshots.rglob("*"):
                if candidate.is_file() and candidate.suffix in (".npz",".pkl",".joblib"):
                    resolved=candidate.resolve(strict=True)
                    if not resolved.is_relative_to(snapshots):
                        raise ValueError("Model path escaped the selected snapshot directory")
                    models.append(str(resolved))
                    resolved.unlink()
        return dict(removed=removed,models_removed=models,bars_retained=before[0],bars_hash=before[1],
                    broker_trades_retained=len(broker_rows),unverified_legacy_archived=len(legacy),
                    legacy_archive=str(archive) if legacy else None)
    finally:
        conn.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database",default="data/max_agent.db")
    parser.add_argument("--snapshots",default="data/snapshots")
    parser.add_argument("--execute",action="store_true",required=True)
    args=parser.parse_args()
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1",8765))==0:
            raise SystemExit("Stop the agent backend on port 8765 before resetting learning data")
    print(json.dumps(reset_data(args.database,args.snapshots),indent=2))
