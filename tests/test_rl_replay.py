from dataclasses import replace

import pytest

from backend.core.models import MarketRegime, RLExitAction
from backend.evolution.rl_exit_agent import ExitTransition, RLExitAgent
from backend.engine.exit_selector import ExitStyleSelector


def scenario(seed=42, mode="TRAIN", baseline=None, ticks=None, tail_jump=0):
    from backend.core.config import TradingConfig
    from backend.core.models import Bar, Side, TradeSignal
    from backend.risk.manager import DEFAULT_SPECS
    from backend.evolution.rl_replay import HistoricalRLReplay

    cfg = TradingConfig()
    cfg.exits.be_at_r = .5
    bars = [Bar(symbol="XAUUSD", timestamp=1736150400 + i * 60, open=2000 + i * .05,
                high=2000.2 + i * .05, low=1999.8 + i * .05, close=2000.05 + i * .05,
                spread_points=2) for i in range(110)]
    for bar in bars[95:]:
        bar.high += tail_jump
    engine = HistoricalRLReplay(cfg, {"XAUUSD": bars}, {"XAUUSD": DEFAULT_SPECS["XAUUSD"]},
                                seed=seed, mode=mode, baseline=baseline, ticks=ticks)
    def controlled_signal(symbol, known_bars, snapshot, regime, context=None):
        price = known_bars[-1].close
        return [TradeSignal(symbol=symbol, strategy_id="micro_breakout", side=Side.BUY,
            entry_price=price, sl_price=price-1, tp_price=price+2, atr=1, confidence=.8, regime=regime)]
    engine.suite.scan_all = controlled_signal
    return engine


def transition(**updates):
    values = dict(state="0:0:0:1", action=RLExitAction.HOLD, reward=-.2, next_state="1:0:0:1",
                  terminal=False, eligible=(RLExitAction.HOLD,), next_eligible=(RLExitAction.HOLD,),
                  regime=MarketRegime.RANGING, time_ms=1000, next_time_ms=2000, execution_cost_r=.1)
    return ExitTransition(**{**values, **updates})


def test_bellman_step_uses_only_eligible_next_actions_and_terminal_does_not_bootstrap():
    agent = RLExitAgent(alpha=1.)
    agent.q_table["1:0:0:1"] = {"HOLD": .5, "MOVE_BE": 100}
    agent.update_transition(transition(), discount=.9)
    assert agent.q_table["0:0:0:1"]["HOLD"] == pytest.approx(.25)
    agent.update_transition(transition(terminal=True, next_state=None, next_eligible=()))
    assert agent.q_table["0:0:0:1"]["HOLD"] == -.2


@pytest.mark.parametrize("changes", [dict(action=RLExitAction.MOVE_BE), dict(reward=float("nan")),
                                      dict(next_time_ms=0), dict(next_eligible=()),
                                      dict(terminal=True), dict(execution_cost_r=-1)])
def test_invalid_rl_transition_rejected(changes):
    with pytest.raises(ValueError):
        transition(**changes)


def test_action_mask_cannot_be_outscored_by_large_negative_q_values():
    agent = RLExitAgent()
    key = agent.encode_state(-1, 0, MarketRegime.RANGING, True)
    agent.q_table[key] = {a.value: -100 for a in RLExitAction}
    agent.q_table[key]["MOVE_BE"] = 100
    assert agent.select_action(-1, 0, MarketRegime.RANGING, True) in (RLExitAction.HOLD, RLExitAction.EXIT_NOW)


def test_exit_selector_snapshot_exactly_restores_statistics():
    selector = ExitStyleSelector()
    selector.record("normal", "XAUUSD", "RANGING", .123456789)
    restored = ExitStyleSelector()
    restored.load_dict(selector.to_dict())
    assert restored.to_dict() == selector.to_dict()


def test_replay_deterministic_resume_retry_and_all_five_learners(tmp_path):
    from backend.evolution.replay_store import ReplayStore

    engine = scenario()
    store = ReplayStore(tmp_path / "one.db")
    partial = engine.run(store, max_events=82)
    assert not partial["completed"]
    report = scenario().run(store)
    _, cursor, saved = store.load(engine.run_id)
    uninterrupted = ReplayStore(tmp_path / "two.db")
    other = scenario().run(uninterrupted)
    assert report == other
    assert store.events(engine.run_id) == uninterrupted.events(engine.run_id)
    assert store.load(engine.run_id) == uninterrupted.load(engine.run_id)
    before = store.events(engine.run_id)
    assert scenario().run(store) == report
    assert store.events(engine.run_id) == before
    assert report["trades"] > 0
    assert all(saved["policy"][key] != engine.initial_policy[key] for key in ("bandit", "exit", "styles", "filters", "tuner"))
    transitions = [e["transition"] for e in before if e["kind"] == "TRANSITION"]
    assert transitions and any(t["terminal"] for t in transitions)
    assert all(t["action"] in t["eligible"] and t["next_time_ms"] >= t["time_ms"] for t in transitions)
    assert all(t["execution_cost_r"] >= 0 for t in transitions)
    assert sum(t["execution_cost_r"] for t in transitions) > 0


def test_checkpoint_conflict_and_failure_do_not_double_learn(tmp_path):
    import sqlite3
    from backend.evolution.replay_store import ReplayStore, ReplayConflict

    engine = scenario()
    store = ReplayStore(tmp_path / "artifact.db")
    _, _, state = store.start(engine.run_id, engine.manifest, engine.initial_state())
    next_state, events = engine.step(state, 0)
    with store.connect() as conn:
        conn.execute("CREATE TRIGGER fail_checkpoint BEFORE INSERT ON replay_events BEGIN SELECT RAISE(ABORT, 'injected failure'); END")
    with pytest.raises(sqlite3.IntegrityError):
        store.checkpoint(engine.run_id, 0, next_state, events)
    assert store.load(engine.run_id)[1:] == (0, state)
    with store.connect() as conn:
        conn.execute("DROP TRIGGER fail_checkpoint")
    store.checkpoint(engine.run_id, 0, next_state, events)
    with pytest.raises(ReplayConflict):
        store.checkpoint(engine.run_id, 0, next_state, events)
    assert store.load(engine.run_id)[1] == 1


def test_frozen_validation_and_caller_champion_are_never_updated(tmp_path):
    from backend.evolution.replay_store import ReplayStore
    from backend.evolution.experience_integrity import fingerprint

    champion = scenario().initial_policy
    before = fingerprint(champion)
    engine = scenario(mode="VALIDATION", baseline=champion)
    store = ReplayStore(tmp_path / "validation.db")
    engine.run(store)
    assert fingerprint(champion) == before
    assert store.load(engine.run_id)[2]["policy"] == champion


def test_replay_artifacts_refuse_main_agent_database(tmp_path):
    import sqlite3
    from backend.evolution.replay_store import ReplayStore

    path = tmp_path / "active.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE snapshots (version TEXT)")
    with pytest.raises(ValueError, match="separate"):
        ReplayStore(path)


def test_supplied_ticks_take_priority_and_only_completed_bars_are_visible():
    from backend.core.models import TickSnapshot

    end = (1736150400 + 85 * 60) * 1000
    quotes = {"XAUUSD": [TickSnapshot(symbol="XAUUSD", bid=2004, ask=2004.03, spread_points=3, timestamp_ms=end-1),
                         TickSnapshot(symbol="XAUUSD", bid=2004.1, ask=2004.13, spread_points=3, timestamp_ms=end)]}
    engine = scenario(ticks=quotes)
    assert engine.market.manifest["modes"]["XAUUSD"] == "BID_ASK_TICKS"
    assert len(engine.market.events) == 2
    assert engine.market.closed_bars(engine.market.events[0])[1] == 84
    assert engine.market.closed_bars(engine.market.events[1])[1] == 85


def test_future_prices_cannot_change_earlier_replay_transitions(tmp_path):
    from backend.evolution.replay_store import ReplayStore

    a, b = scenario(), scenario(tail_jump=500)
    assert a.run_id != b.run_id
    first, second = ReplayStore(tmp_path / "a.db"), ReplayStore(tmp_path / "b.db")
    a.run(first, max_events=90)
    b.run(second, max_events=90)
    assert first.events(a.run_id) == second.events(b.run_id)
