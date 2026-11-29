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
    first = portfolio()
    second = portfolio()
    # Change future interval outcomes, retaining their opening quote.
    for event in second.market.events:
        for quote in event["closes"]:
            if quote["symbol"] == "EURUSD" and quote["ordinal"] >= 85:
                quote["high"] += .1
                quote["close"] += .05
    stores = [ReplayStore(tmp_path / f"future{i}.db") for i in range(2)]
    for engine, store in zip((first, second), stores):
        engine.run(store, max_events=85)
    assert stores[0].load(first.run_id)[2] == stores[1].load(second.run_id)[2]
