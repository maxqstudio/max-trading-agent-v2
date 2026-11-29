from copy import deepcopy

import pytest

from backend.core.config import TradingConfig
from backend.core.models import Bar, Side, TradeSignal
from backend.evolution.replay_store import ReplayStore
from backend.risk.manager import DEFAULT_SPECS


def portfolio(symbols=("EURUSD", "GBPUSD"), *, assumptions=None, configure=None, ticks=None):
    from backend.evolution.portfolio_replay import PortfolioReplay

    config = TradingConfig()
    config.risk.half_kelly_enabled = False
    config.risk.max_concurrent_positions = 4
    config.risk.max_usd_correlated_positions = 4
    config.paper.max_hold_min = 5
    config.ai.rl_exit_enabled = False
    config.exits.be_at_r = 100
    config.exits.trail_start_r = 100
    if configure:
        configure(config)
    bars = {s: [Bar(symbol=s, timestamp=1736150400 + i * 60, open=1.1 + i * .00001,
                    high=1.10002 + i * .00001, low=1.09998 + i * .00001,
                    close=1.10001 + i * .00001, spread_points=2) for i in range(100)] for s in symbols}
    specs = {s: DEFAULT_SPECS["EURUSD"].model_copy(update={"symbol": s, "broker_symbol": s}) for s in symbols}
    settings = dict(margin_per_lot={s: 1000. for s in symbols}, max_total_risk_pct=2.)
    settings.update(assumptions or {})
    engine = PortfolioReplay(config, bars, specs, assumptions=settings, ticks=ticks)

    def signal(symbol, known, indicators, regime, context=None):
        price = known[-1].close
        return [TradeSignal(symbol=symbol, strategy_id="micro_breakout", side=Side.BUY,
            entry_price=price, sl_price=price-.001, tp_price=price+.002,
            atr=.001, confidence=.8, regime=regime)]
    engine.suite.scan_all = signal
    return engine


def ledger(store, run_id):
    return store.events(run_id)


def test_shared_account_concurrent_risk_and_chronological_ledger(tmp_path):
    engine = portfolio()
    store = ReplayStore(tmp_path / "p.db")
    report = engine.run(store)
    events = ledger(store, engine.run_id)
    opens = [e for e in events if e["kind"] == "OPEN"]
    assert {e["symbol"] for e in opens} == {"EURUSD", "GBPUSD"}
    assert report["max_concurrent_positions"] == 2
    assert report["equity"] == pytest.approx(10000 + report["net_money"])
    assert report["margin"] == 0
    assert report["max_open_risk_pct"] <= 2 + 1e-8
    assert [e["time_ms"] for e in events] == sorted(e["time_ms"] for e in events)
    assert all(e["time_ms"] >= e["decision_ms"] for e in opens)


@pytest.mark.parametrize("setting,reason", [
    ({"max_total_risk_pct": .6}, "PORTFOLIO_RISK"),
    ({"margin_per_lot": {"EURUSD": 20000., "GBPUSD": 20000.}}, "MARGIN"),
])
def test_pending_reservations_share_budget(tmp_path, setting, reason):
    engine = portfolio(assumptions=setting)
    store = ReplayStore(tmp_path / "risk.db")
    report = engine.run(store)
    events = ledger(store, engine.run_id)
    assert any(e["kind"] == "BLOCK" and e["reason"] == reason for e in events)
    assert report["max_concurrent_positions"] <= 1


def test_portfolio_restart_and_frozen_policy(tmp_path):
    engine = portfolio()
    initial = deepcopy(engine.initial_policy)
    store = ReplayStore(tmp_path / "resume.db")
    engine.run(store, max_events=65)
    resumed = portfolio().run(store)
    full = ReplayStore(tmp_path / "full.db")
    assert resumed == portfolio().run(full)
    assert store.events(engine.run_id) == full.events(engine.run_id)
    assert store.load(engine.run_id)[2]["policy"] == initial


def test_future_candle_cannot_fund_an_earlier_other_symbol_fill(tmp_path):
    from backend.evolution.portfolio_replay import PortfolioReplay

    first = portfolio()
    future = deepcopy(first.market.bars)
    for bar in future["EURUSD"][85:]:
        bar.high += .1
        bar.close += .05
    second = PortfolioReplay(first.config, future, first.specs, assumptions=first.assumptions.model_dump())
    second.suite.scan_all = first.suite.scan_all
    assert first.run_id != second.run_id
    stores = [ReplayStore(tmp_path / f"future{i}.db") for i in range(2)]
    for engine, store in zip((first, second), stores):
        engine.run(store, max_events=85)
    assert stores[0].load(first.run_id)[2] == stores[1].load(second.run_id)[2]


@pytest.mark.parametrize("field,reason", [("max_concurrent_positions", "MAX_POSITIONS"),
                                           ("max_usd_correlated_positions", "USD_CORRELATION_CAP")])
def test_existing_risk_caps_include_pending_reservations(tmp_path, field, reason):
    engine = portfolio(configure=lambda cfg: setattr(cfg.risk, field, 1))
    store = ReplayStore(tmp_path / "cap.db")
    result = engine.run(store)
    assert result["max_concurrent_positions"] == 1
    assert any(e.get("reason") == reason for e in ledger(store, engine.run_id))


def test_rejections_cost_stress_and_swap_are_deterministic(tmp_path):
    engine = portfolio(assumptions={"reject_probability": 1.})
    store = ReplayStore(tmp_path / "reject.db")
    result = engine.run(store)
    assert result["trades"] == 0
    assert any(e.get("reason") == "BROKER_REJECTION" for e in ledger(store, engine.run_id))
    stressed = portfolio(assumptions={"session_cost_multipliers": {"london": 3.}, "slippage_jitter_points": 2.})
    assert stressed.run_id != portfolio().run_id
    assert stressed.market.manifest["events_hash"] != portfolio().market.manifest["events_hash"]
    position = dict(symbol="EURUSD", side="BUY", entry=1.1, swap_accrued=3., initial_volume=1.)
    assert stressed._net(position, 1.1, .5) == pytest.approx(stressed._net({**position, "swap_accrued": 0.}, 1.1, .5) - 1.5)


def test_persistent_kill_switch_clears_pending_and_closes_portfolio(tmp_path):
    kill_at = (1736150400 + 83 * 60) * 1000
    engine = portfolio(assumptions={"kill_at_ms": kill_at})
    store = ReplayStore(tmp_path / "kill.db")
    engine.run(store, max_events=84)
    state = store.load(engine.run_id)[2]
    assert state["killed"] and not state["pending"]
    assert not engine._positions(state)
    report = portfolio(assumptions={"kill_at_ms": kill_at}).run(store)
    assert report["killed"]
    assert all(e["time_ms"] < kill_at for e in ledger(store, engine.run_id) if e["kind"] == "OPEN")
    assert any(e.get("reason") == "PORTFOLIO_KILL_SWITCH" for e in ledger(store, engine.run_id) if e["kind"] == "CLOSE")


def test_pending_expiry_without_next_quote(tmp_path):
    engine = portfolio(symbols=("EURUSD",), configure=lambda c: setattr(c.risk, "consecutive_loss_limit", 100))
    # Closed-bar signal at 80m, but the next opening quote is absent.
    engine.market.events[80]["quotes"] = []
    store = ReplayStore(tmp_path / "expiry.db")
    engine.run(store)
    assert any(e.get("reason") == "ORDER_EXPIRED" for e in ledger(store, engine.run_id))


def test_missing_explicit_margin_is_rejected():
    with pytest.raises(ValueError, match="margin_per_lot"):
        portfolio(assumptions={"margin_per_lot": {}})


def test_correlated_day_bootstrap_preserves_market_blocks_and_cost_stress():
    from backend.evolution.portfolio_stress import block_bootstrap_stress

    trades = [dict(time_ms=(1736150400 + day * 86400 + i * 60) * 1000,
                   symbol=symbol, net_money=-10 if day % 2 else 12, transaction_costs=2.)
              for day in range(4) for i, symbol in enumerate(("EURUSD", "GBPUSD"))]
    base = block_bootstrap_stress(trades, initial_equity=1000, iterations=100, seed=42)
    stress = block_bootstrap_stress(trades, initial_equity=1000, iterations=100, seed=42, cost_multiplier=3.)
    assert base == block_bootstrap_stress(trades, initial_equity=1000, iterations=100, seed=42)
    assert base["block_count"] == 4 and base["minimum_block_trades"] == 2
    assert stress["median_return_pct"] < base["median_return_pct"]
    assert stress["p95_max_dd_pct"] > base["p95_max_dd_pct"]
    assert base["evidence"] == "INSUFFICIENT_EVIDENCE"


@pytest.mark.parametrize("settings", [dict(max_total_risk_pct=0), dict(max_margin_fraction=1.1),
    dict(max_quote_age_ms=-1), dict(reject_probability=1.1), dict(slippage_jitter_points=-1),
    dict(margin_per_lot={"EURUSD": float("nan"), "GBPUSD": 1}),
    dict(session_cost_multipliers={"late": .5}), dict(swap_cost_per_lot_day={"EURUSD": -1})])
def test_invalid_portfolio_assumptions_fail_closed(settings):
    with pytest.raises(ValueError):
        portfolio(assumptions=settings)


def test_partial_settlement_and_final_close_reconcile_shared_equity(tmp_path):
    from backend.evolution.replay_policies import ReplayPolicies

    engine = portfolio()
    store = ReplayStore(tmp_path / "partial.db")
    engine.run(store, max_events=37)
    state = store.load(engine.run_id)[2]
    p = next(p for p in state["books"]["EURUSD"] if p["account_role"])
    p.update(action="PARTIAL_50", action_pending=True, tp=2., sl=1., partial=False,
             eligible=["HOLD", "PARTIAL_50"])
    before = state["account"]["balance"]
    volume = p["volume"]
    quote = dict(state["quotes"]["EURUSD"], open=p["entry"]+.0001, low=p["entry"]+.0001,
                 high=p["entry"]+.0001, close=p["entry"]+.0001, time_ms=p["state_ms"]+1,
                 start_ms=p["state_ms"]+1, defer_policy_decision=True)
    state["quotes"]["EURUSD"] = quote
    policies, events = ReplayPolicies(engine.config, 42, state["policy"]), []
    engine._advance_book(state, quote, policies, events)
    assert p["volume"] < volume and p["partial"]
    assert state["account"]["balance"] == pytest.approx(before + p["realized"])
    engine._advance_book(state, quote, policies, events, force=True)
    close = next(e for e in events if e["kind"] == "CLOSE" and e["account_role"])
    assert state["account"]["balance"] == pytest.approx(before + close["net_money"])


def test_stale_other_symbol_blocks_new_admission(tmp_path):
    from backend.evolution.replay_policies import ReplayPolicies

    engine = portfolio()
    store = ReplayStore(tmp_path / "stale.db")
    engine.run(store, max_events=36)
    state = store.load(engine.run_id)[2]
    state["quotes"]["EURUSD"]["time_ms"] -= 1000000
    p = next(p for p in state["books"]["GBPUSD"] if p["account_role"])
    pending = dict(opportunity=p["opportunity"])
    events = []
    engine._open(state, pending, state["quotes"]["GBPUSD"], engine._shields(state),
                 ReplayPolicies(engine.config,42,state["policy"]), events)
    assert events[-1]["reason"] == "STALE_PORTFOLIO_QUOTE"


def test_process_crash_portfolio_resume_matches_uninterrupted(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    artifact = tmp_path / "crash.db"
    code = ("import sys,os;sys.path.insert(0,'tests');from test_portfolio_replay import portfolio;"
            "from backend.evolution.replay_store import ReplayStore;"
            "portfolio().run(ReplayStore(sys.argv[1]),max_events=36);os._exit(73)")
    process = subprocess.run([sys.executable, "-c", code, str(artifact)], cwd=Path(__file__).resolve().parents[1])
    assert process.returncode == 73
    engine = portfolio()
    resumed = ReplayStore(artifact)
    report = engine.run(resumed)
    normal = ReplayStore(tmp_path / "normal.db")
    assert report == portfolio().run(normal)
    assert resumed.events(engine.run_id) == normal.events(engine.run_id)


def test_portfolio_cli_e2e_keeps_source_immutable_and_reports_simulation(tmp_path):
    import json
    import sqlite3
    import yaml
    from datetime import datetime, timezone
    from scripts.backtest_portfolio import parser, run

    setup = portfolio()
    source = tmp_path / "bars.db"
    with sqlite3.connect(source) as conn:
        conn.execute("CREATE TABLE bars (symbol TEXT,timeframe TEXT,timestamp INTEGER,open REAL,high REAL,low REAL,close REAL,volume REAL,spread_points REAL)")
        conn.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?)", [tuple(b.model_dump().values())
                         for values in setup.market.bars.values() for b in values])
        before = list(conn.iterdump())
    cfg, assumptions = tmp_path / "config.yaml", tmp_path / "assumptions.json"
    cfg.write_text(yaml.safe_dump(setup.config.model_dump(mode="json")))
    assumptions.write_text(json.dumps(setup.assumptions.model_dump(mode="json")))
    stamp = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat()
    start = setup.market.bars["EURUSD"][0].timestamp
    args = parser().parse_args(["--source-db", str(source), "--artifacts", str(tmp_path / "portfolio.db"),
        "--config",str(cfg),"--assumptions-json",str(assumptions),"--from-utc",stamp(start),
        "--to-utc",stamp(start+100*60),"--compare"])
    report = run(args)
    assert report["simulation_only"] and not report["promotion_authorized"]
    assert report["comparison"]["baseline"]["portfolio"]["completed"]
    assert "phase02_independent_accounts" in report["comparison"]["baseline"]
    assert report["legacy"] is not None
    with sqlite3.connect(source) as conn:
        assert list(conn.iterdump()) == before
    args.artifacts = str(source)
    with pytest.raises(ValueError, match="must differ"):
        run(args)


def test_daily_drawdown_is_shared_and_blocks_boundary_reentry(tmp_path):
    engine = portfolio(configure=lambda c: setattr(c.risk, "max_daily_drawdown_pct", .3))
    store = ReplayStore(tmp_path / "daily.db")
    engine.run(store, max_events=36)
    state = store.load(engine.run_id)[2]
    position = next(p for p in state["books"]["EURUSD"] if p["account_role"])
    for event in engine.market.events[36]["closes"]:
        if event["symbol"] == "EURUSD":
            event.update(open=position["entry"]-.002, low=position["entry"]-.002,
                         high=position["entry"]-.002, close=position["entry"]-.002)
    engine.run(store, max_events=1)
    locked = store.load(engine.run_id)[2]
    assert locked["account"]["daily_locked"]
    assert not engine._positions(locked)
    assert not locked["pending"]
    now = engine.market.events[36]["time_ms"]
    assert not any(e["kind"] == "OPEN" and e["time_ms"] == now for e in store.events(engine.run_id))


def test_safety_close_waits_for_a_fresh_quote_after_disconnect(tmp_path):
    now = (1736150400 + 36 * 60) * 1000
    engine = portfolio(assumptions={"kill_at_ms": now})
    group = engine.market.events[36]
    for phase in ("quotes", "closes", "scans"):
        group[phase] = [e for e in group[phase] if e["symbol"] != "GBPUSD"]
    store = ReplayStore(tmp_path / "disconnect.db")
    engine.run(store, max_events=37)
    state = store.load(engine.run_id)[2]
    assert state["killed"]
    assert any(p["symbol"] == "GBPUSD" for p in engine._positions(state))
    assert not any(e["kind"] == "CLOSE" and e["symbol"] == "GBPUSD" and e["time_ms"] == now
                   for e in store.events(engine.run_id))
    engine.run(store, max_events=1)
    assert not engine._positions(store.load(engine.run_id)[2])


def test_dynamic_broker_symbols_and_input_order_have_identical_manifests(tmp_path):
    from backend.evolution.portfolio_replay import PortfolioReplay

    one = portfolio(symbols=("EURUSD.m", "GBPUSD.m"))
    two = PortfolioReplay(one.config, dict(reversed(list(one.market.bars.items()))), one.specs,
                          assumptions=one.assumptions.model_dump())
    two.suite.scan_all = one.suite.scan_all
    assert one.run_id == two.run_id
    result = one.run(ReplayStore(tmp_path / "dynamic.db"))
    assert result["trades"] > 0
    assert set(result["market"]) == {"EURUSD.m", "GBPUSD.m"}


def test_observation_density_does_not_enable_candle_entry_before_it_closes(tmp_path):
    from backend.core.models import TickSnapshot

    # No ticks arrive until after the first known bar closes; scanning sees only
    # the completed prefix even if many quotes arrive within one millisecond.
    ticks = {s: [TickSnapshot(symbol=s, bid=1.1004+i*.000001, ask=1.10042+i*.000001, spread_points=2,
                    timestamp_ms=(1736150400+35*60)*1000 + i//2) for i in range(6)]
             for s in ("EURUSD", "GBPUSD")}
    engine = portfolio(ticks=ticks)
    observed = []
    scanner = engine.suite.scan_all
    def known_only(symbol, bars, indicators, regime, context=None):
        observed.append((symbol, bars[-1].timestamp))
        return scanner(symbol, bars, indicators, regime, context)
    engine.suite.scan_all = known_only
    store = ReplayStore(tmp_path / "ticks.db")
    result = engine.run(store)
    assert observed and all(timestamp+60 <= 1736150400+35*60 for _, timestamp in observed)
    assert result["margin"] == 0
    assert not engine._positions(store.load(engine.run_id)[2])


def test_margin_admission_includes_stressed_exit_slippage(tmp_path):
    probe = portfolio(symbols=("EURUSD",), assumptions={"slippage_jitter_points": 50.})
    store = ReplayStore(tmp_path / "estimate.db")
    probe.run(store, max_events=36)
    state = store.load(probe.run_id)[2]
    position = probe._positions(state)[0]
    equity = probe._totals(state)[0]
    spec = probe.specs["EURUSD"]
    extra_exit_cost = (position["exit_slip"] - probe.slippage) * spec.point * spec.tick_value / spec.tick_size * position["volume"]
    assert extra_exit_cost > 0
    boundary = (equity + extra_exit_cost / 2) / position["volume"]
    engine = portfolio(symbols=("EURUSD",), assumptions={"slippage_jitter_points": 50.,
                       "margin_per_lot": {"EURUSD": boundary}})
    checked = ReplayStore(tmp_path / "boundary.db")
    engine.run(checked, max_events=36)
    assert not engine._positions(checked.load(engine.run_id)[2])
    assert any(e.get("reason") == "MARGIN" for e in checked.events(engine.run_id))
