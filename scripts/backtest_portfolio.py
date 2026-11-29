"""Read-only historical portfolio research; never dispatches orders or promotes policies."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.replay_rl import read_bars, utc_seconds
from backend.core.config import load_trading_config
from backend.core.models import SymbolSpec, TickSnapshot
from backend.evolution.backtester import CausalBacktester
from backend.evolution.portfolio_replay import PortfolioReplay
from backend.evolution.portfolio_stress import block_bootstrap_stress
from backend.evolution.replay_store import ReplayStore
from backend.evolution.rl_replay import HistoricalRLReplay, REPLAY_VERSION
from backend.risk.manager import DEFAULT_SPECS


def run(args):
    start, end = utc_seconds(args.from_utc), utc_seconds(args.to_utc)
    if start >= end or not 80 <= args.max_bars <= 100000:
        raise ValueError("Choose increasing UTC dates and 80..100000 bars per symbol")
    config = load_trading_config(args.config, local_path=None)
    protected = [args.source_db, config.app.database_path]
    if args.policy_db:
        protected.append(args.policy_db)
    if Path(args.artifacts).resolve() in {Path(p).resolve() for p in protected}:
        raise ValueError("Portfolio artifacts must differ from source, policy and active databases")
    bars = read_bars(args.source_db, start, end, args.max_bars)
    if not bars:
        raise ValueError("No closed historical bars")
    specs = {s: DEFAULT_SPECS[s].model_copy(deep=True) for s in bars if s in DEFAULT_SPECS}
    if args.specs_json:
        specs.update({s: SymbolSpec.model_validate(v) for s, v in json.loads(Path(args.specs_json).read_text()).items()})
    if set(bars) - set(specs):
        raise ValueError("Dynamic symbols require explicit --specs-json")
    ticks = None
    if args.ticks_json:
        raw = json.loads(Path(args.ticks_json).read_text())
        if any("timestamp_ms" not in t for quotes in raw.values() for t in quotes):
            raise ValueError("Historical ticks need explicit timestamps")
        ticks = {s: [TickSnapshot.model_validate(t) for t in quotes if start * 1000 <= t["timestamp_ms"] <= end * 1000]
                 for s, quotes in raw.items()}
    assumptions = json.loads(Path(args.assumptions_json).read_text())
    calendar = Path(config.shields.news_file)
    news = json.loads(calendar.read_text()).get("events", []) if calendar.exists() else []
    policies = {"baseline": None}
    if bool(args.policy_db) != bool(args.policy_run):
        raise ValueError("Supply both --policy-db and --policy-run")
    if args.policy_db:
        with sqlite3.connect(Path(args.policy_db).resolve().as_uri() + "?mode=ro", uri=True) as conn:
            row = conn.execute("SELECT manifest,state FROM replay_runs WHERE run_id=?", (args.policy_run,)).fetchone()
        if not row:
            raise ValueError("Candidate run not found")
        manifest, state = map(json.loads, row)
        if manifest.get("version") != REPLAY_VERSION or manifest.get("mode") != "TRAIN" or not state["completed"]:
            raise ValueError("Candidate must be a complete supported offline training run")
        if start * 1000 < manifest["market"]["data_end_ms"]:
            raise ValueError("Evaluation must follow candidate training coverage")
        if config.model_dump(mode="json") != manifest["config"]:
            raise ValueError("Use the candidate training configuration snapshot")
        policies = {"baseline": manifest["initial_policy"], "candidate": state["policy"]}
    store = ReplayStore(args.artifacts)
    slip = config.paper.slippage_points if config.paper.slippage_points is not None else 2.
    comparisons = {}
    for name, policy in policies.items():
        engine = PortfolioReplay(config, bars, specs, assumptions=assumptions, baseline=policy, ticks=ticks,
                                 seed=args.seed, news_events=news, slippage_points=slip)
        began = perf_counter()
        report = engine.run(store)
        elapsed = perf_counter() - began
        ledger = store.events(engine.run_id)
        selected = [e for e in ledger if e["kind"] == "CLOSE" and e["account_role"]]
        comparisons[name] = dict(portfolio=report, manifest=engine.manifest,
            block_stress=block_bootstrap_stress(selected, initial_equity=config.paper.start_equity,
                                               seed=args.seed, block_length=2),
            cost_stress=block_bootstrap_stress(selected, initial_equity=config.paper.start_equity,
                                              seed=args.seed, block_length=2, cost_multiplier=2.),
            elapsed_seconds=elapsed, block_reasons=dict(Counter(
                e["reason"] for e in ledger if e["kind"] == "BLOCK")))
        if args.compare:
            independent = HistoricalRLReplay(config, bars, specs, baseline=policy, mode="VALIDATION", ticks=ticks,
                seed=args.seed, news_events=news, slippage_points=slip, exploration=0.)
            comparisons[name]["phase02_independent_accounts"] = independent.run(store)
    if args.compare:
        began = perf_counter()
        legacy, trades, _ = CausalBacktester(slippage_points=slip, initial_equity=config.paper.start_equity).run(bars, config, specs)
        legacy_result = dict(metrics=legacy.model_dump(mode="json"), net_money=sum(t.pnl_money for t in trades),
            estimated_commission=sum(t.commission for t in trades), elapsed_seconds=perf_counter()-began,
            caveat="Legacy sizing, fixed lifecycle and inference defaults differ; diagnostic comparator, not matched policy ablation")
    else:
        legacy_result = None
    return dict(comparison=comparisons, legacy=legacy_result, evidence="INSUFFICIENT_EVIDENCE",
                promotion_authorized=False, simulation_only=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-db", required=True)
    p.add_argument("--artifacts", default="data/portfolio_replay.db")
    p.add_argument("--assumptions-json", required=True)
    p.add_argument("--config", default="config/default.yaml")
    p.add_argument("--from-utc", required=True)
    p.add_argument("--to-utc", required=True)
    p.add_argument("--max-bars", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--specs-json")
    p.add_argument("--ticks-json")
    p.add_argument("--policy-db")
    p.add_argument("--policy-run")
    p.add_argument("--compare", action="store_true")
    return p


if __name__ == "__main__":
    try:
        print(json.dumps(run(parser().parse_args()), indent=2, allow_nan=False))
    except (ValueError, KeyError, sqlite3.Error) as exc:
        raise SystemExit(str(exc)) from exc
