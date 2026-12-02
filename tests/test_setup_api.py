"""Dashboard Setup page API: token-protected, keys masked, allow-listed .env writes, fallbacks."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.api.routes import create_app
from backend.core.config import EnvSettings, load_trading_config
from backend.core.env_file import EnvWriteError, update_env_file
from backend.engine.orchestrator import TradingOrchestrator
from backend.llm.base import LLMResult
from backend.llm.models_catalog import list_models
from backend.llm.router import LLMRouter
from backend.llm.settings import load_chain, resolve_provider
from backend.storage.database import Database

CTRL = "c" * 32
SECRET = "sk-ant-api03-SECRETSECRETSECRET-1234"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for k in list(__import__("os").environ):
        if k.endswith(("_API_KEY", "_MODEL", "_FALLBACK_MODELS", "_BASE_URL")) or k == "LLM_PROVIDER_CHAIN":
            monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)
    env_path = tmp_path / ".env"
    env_path.write_text(f"# my comment\nBRIDGE_AUTH_TOKEN={'b' * 32}\nCONTROL_API_TOKEN={CTRL}\nALLOW_LIVE_TRADING=false\n")
    cfg = load_trading_config(Path(__file__).resolve().parent.parent / "config" / "default.yaml", local_path=None)
    cfg.app.database_path = str(tmp_path / "s.db")
    cfg.app.snapshots_dir = str(tmp_path / "snaps")
    cfg.app.kill_switch_path = str(tmp_path / "kill.json")
    env = EnvSettings(bridge_auth_token="b" * 32, control_api_token=CTRL, _env_file=None)
    orch = TradingOrchestrator(cfg, env, Database(cfg.app.database_path), llm_router=LLMRouter(resolved=[]))
    app = create_app(orch)
    with TestClient(app, headers={"X-Control-Token": CTRL}) as c:
        yield c, env_path, orch


def test_setup_requires_control_token(client):
    c, _, _ = client
    assert c.get("/api/setup", headers={"X-Control-Token": "wrong" * 6}).status_code == 401


def test_save_key_is_masked_and_written_only_to_env(client):
    c, env_path, orch = client
    r = c.put("/api/setup/llm", json={"chain": ["anthropic", "gemini"], "providers": {
        "anthropic": {"api_key": SECRET, "model": "claude-opus-5-5", "fallback_models": ["claude-sonnet-5-5"]}}})
    assert r.status_code == 200, r.text
    assert SECRET not in r.text
    text = env_path.read_text()
    assert f"ANTHROPIC_API_KEY={SECRET}" in text
    assert "LLM_PROVIDER_CHAIN=anthropic,gemini" in text
    assert "ANTHROPIC_FALLBACK_MODELS=claude-sonnet-5-5" in text
    assert "# my comment" in text and "ALLOW_LIVE_TRADING=false" in text
    got = c.get("/api/setup").json()
    assert SECRET not in str(got)
    anth = next(p for p in got["llm"]["providers"] if p["name"] == "anthropic")
    assert anth["api_key_masked"] == "..." + SECRET[-4:]
    assert anth["fallback_models"] == ["claude-sonnet-5-5"]
    assert got["llm"]["chain"] == ["anthropic", "gemini"]
    # router reloaded in place
    assert [r.name for r in orch.llm.active] == ["anthropic"]


def test_blank_key_keeps_existing_and_clear_removes(client):
    c, env_path, _ = client
    c.put("/api/setup/llm", json={"chain": ["anthropic"], "providers": {"anthropic": {"api_key": SECRET}}})
    c.put("/api/setup/llm", json={"chain": ["anthropic"], "providers": {"anthropic": {"api_key": ""}}})
    assert SECRET in env_path.read_text()
    c.put("/api/setup/llm", json={"chain": ["anthropic"], "providers": {"anthropic": {"clear_key": True}}})
    assert "ANTHROPIC_API_KEY" not in env_path.read_text()


def test_live_trading_and_tokens_cannot_be_written(tmp_path: Path):
    p = tmp_path / ".env"
    p.write_text("ALLOW_LIVE_TRADING=false\n")
    for key in ("ALLOW_LIVE_TRADING", "CONTROL_API_TOKEN", "BRIDGE_AUTH_TOKEN", "SOMETHING_ELSE"):
        with pytest.raises(EnvWriteError):
            update_env_file(p, {key: "true"})
    with pytest.raises(EnvWriteError):
        update_env_file(p, {"ANTHROPIC_MODEL": "x\nALLOW_LIVE_TRADING=true"})
    assert p.read_text() == "ALLOW_LIVE_TRADING=false\n"


def test_unknown_provider_rejected(client):
    c, _, _ = client
    assert c.put("/api/setup/llm", json={"chain": ["evil"]}).status_code == 400


def test_supervisor_settings_saved_to_local_yaml(client, tmp_path: Path):
    c, _, orch = client
    r = c.put("/api/setup/supervisor", json={"timeout_s": 4, "daily_budget_usd": 2.5, "on_unavailable": "allow"})
    assert r.status_code == 200, r.text
    assert orch.supervisor.settings.timeout_s == 4
    assert orch.supervisor.settings.on_unavailable == "allow"
    local = (tmp_path / "config" / "local.yaml").read_text()
    assert "daily_budget_usd: 2.5" in local
    assert c.put("/api/setup/supervisor", json={"timeout_s": 999}).status_code == 422


def test_local_yaml_cannot_set_trading_mode(tmp_path: Path):
    local = tmp_path / "local.yaml"
    local.write_text("app:\n  trading_mode: MT5_LIVE\nsupervisor:\n  timeout_s: 3\n")
    cfg = load_trading_config(Path(__file__).resolve().parent.parent / "config" / "default.yaml", local_path=local)
    assert cfg.app.trading_mode.value == "SHADOW_ONLY"
    assert cfg.supervisor.timeout_s == 3


def _rp(name: str, **env: str):
    return resolve_provider(name, {k: v for k, v in env.items()})


async def test_list_models_openai_compat_and_anthropic():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/models"):
            assert request.headers["x-api-key"] == "k" * 20
            return httpx.Response(200, json={"data": [{"id": "claude-haiku-5-5", "display_name": "Haiku"}, {"id": "claude-opus-5-5"}]})
        assert request.headers["authorization"] == "Bearer " + "g" * 20
        return httpx.Response(200, json={"data": [{"id": "models/gemini-2.5-flash"}, {"id": "gemini-2.5-pro"}]})

    t = httpx.MockTransport(handler)
    a = await list_models(_rp("anthropic", ANTHROPIC_API_KEY="k" * 20), transport=t)
    assert [m["id"] for m in a] == ["claude-haiku-5-5", "claude-opus-5-5"]
    g = await list_models(_rp("gemini", GEMINI_API_KEY="g" * 20), transport=t)
    assert [m["id"] for m in g] == ["gemini-2.5-flash", "gemini-2.5-pro"]


async def test_list_models_bad_key_message_has_no_key():
    from backend.llm.models_catalog import ModelListError

    t = httpx.MockTransport(lambda r: httpx.Response(401, json={"error": "bad key " + "z" * 20}))
    with pytest.raises(ModelListError) as ei:
        await list_models(_rp("openai", OPENAI_API_KEY="z" * 20), transport=t)
    assert "z" * 20 not in str(ei.value)


async def test_router_tries_fallback_model_before_next_provider():
    from backend.llm.base import LLMRequest

    calls: list[str] = []

    class Fake:
        def __init__(self, rp):
            self.rp = rp

        async def complete(self, req):
            calls.append(f"{self.rp.name}:{self.rp.model}")
            if self.rp.model == "main-model":
                raise RuntimeError("overloaded")
            return LLMResult(data={"ok": True}, provider=self.rp.name, model=self.rp.model, latency_ms=1.0)

    resolved = load_chain(None, overrides={
        "LLM_PROVIDER_CHAIN": "anthropic,gemini",
        "ANTHROPIC_API_KEY": "k" * 20, "ANTHROPIC_MODEL": "main-model", "ANTHROPIC_FALLBACK_MODELS": "backup-model",
        "GEMINI_API_KEY": "g" * 20,
    })
    router = LLMRouter(resolved=resolved, factory=Fake)
    res, _ = await router.complete(LLMRequest(task="t", system="s", user="u", schema={}))
    assert res.model == "backup-model"
    assert calls == ["anthropic:main-model", "anthropic:backup-model"]


def test_paper_compare_and_exit_settings(client):
    c, _, orch = client
    c.portal.call(orch.db.connect)  # the fixture does not start the engine
    r = c.get("/api/paper/compare").json()
    assert [row["book"] for row in r["rows"]] == ["full", "veto", "mt5"]
    assert "learning" not in r
    assert "status" in r["rows"][0]
    r = c.put("/api/setup/exits", json={"be_at_r": 0.4}).json()
    assert r["exits"]["be_at_r"] == 0.4
    assert "hit_run" not in c.get("/api/setup").json()
    assert c.put("/api/setup/exits", json={"be_at_r": 9}).status_code == 422
    assert c.put("/api/setup/exits", json={"hit_min_net_profit": 2.5}).status_code == 422
    assert "breakeven_win_rate" in c.get("/api/paper/compare").json()["rows"][0]


def test_broker_costs_learned_from_mt5_and_manual_override(client):
    from backend.core.models import MarketRegime, Side, TradeRecord

    c, _, orch = client
    c.portal.call(orch.db.connect)
    orch.config.paper.commission_per_lot = None  # Exercise auto costs independently of the chosen account estimate.
    sym = orch.config.instruments.symbols[0]
    view = c.get("/api/setup").json()["costs"]
    row = next(r for r in view["symbols"] if r["symbol"] == sym)
    assert row["commission_source"] == "default" and row["mt5_trades"] == 0

    async def add_trades():
        for i, comm in enumerate((-0.35, -0.35, -0.40)):
            await orch.db.save_trade(TradeRecord(
                symbol=sym, strategy_id="s", regime=MarketRegime.RANGING, side=Side.BUY, volume=0.10,
                entry_price=1, exit_price=1, sl_price=1, tp_price=1, open_time=i, close_time=i + 1,
                pnl_money=1.0, pnl_r=0.1, commission=comm, slippage_points=2.0, version_id="v1", execution_origin="MT5_DEMO",
            ))
        await orch._learn_broker_costs()

    c.portal.call(add_trades)
    row = next(r for r in c.get("/api/setup").json()["costs"]["symbols"] if r["symbol"] == sym)
    # 0.35 entry commission on 0.10 lot -> 7.00 per lot round trip
    assert row["commission_source"] == "mt5" and row["commission_per_lot"] == 7.0
    assert row["slippage_points"] == 2.0 and row["mt5_trades"] == 3

    r = c.put("/api/setup/costs", json={"commission_per_lot": 3.5, "slippage_points": None}).json()
    row = next(x for x in r["symbols"] if x["symbol"] == sym)
    assert row["commission_source"] == "manual" and row["commission_per_lot"] == 3.5
    assert row["slippage_source"] == "mt5"
    assert orch.paper_costs(sym)["commission_per_lot"] == 3.5


def test_filters_setup_api(client):
    c, _, orch = client
    c.portal.call(orch.db.connect)
    view = c.get("/api/setup").json()["filters"]
    assert view["settings"]["htf_mode"] == "auto" and set(view["htf"]) == {"M15", "H1", "BOTH"}
    r = c.put("/api/setup/filters", json={"htf_mode": "on", "htf_timeframe": "BOTH", "session_mode": "on",
                                          "blocked_sessions": ["asia"], "news_enabled": False, "news_buffer_minutes": 30})
    assert r.status_code == 200, r.text
    assert r.json()["settings"]["htf_timeframe"] == "BOTH" and r.json()["news"]["buffer_minutes"] == 30
    assert orch.shields.config.news_blackout_enabled is False  # live shields see the change
    assert c.put("/api/setup/filters", json={"htf_mode": "maybe"}).status_code == 422
    assert c.put("/api/setup/filters", json={"blocked_sessions": ["mars"]}).status_code == 422


def test_put_setup_llm_saves_cross_provider_main_and_fast_chains(client):
    c, env_path, orch = client
    r = c.put(
        "/api/setup/llm",
        json={
            "chain": ["openai", "gemini"],
            "main_chain": ["openai:gpt-6-luna", "gemini:gemini-2.5-pro"],
            "fast_chain": ["gemini:gemini-3.5-flash-lite", "openai:gpt-5-mini"],
            "providers": {
                "openai": {"api_key": "sk-test-openai-12345678"},
                "gemini": {"api_key": "AIza-test-gemini-12345678"},
            },
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["llm"]["main_chain"] == ["openai:gpt-6-luna", "gemini:gemini-2.5-pro"]
    assert body["llm"]["fast_chain"] == ["gemini:gemini-3.5-flash-lite", "openai:gpt-5-mini"]
    env_text = env_path.read_text(encoding="utf-8")
    assert "LLM_MAIN_CHAIN=openai:gpt-6-luna,gemini:gemini-2.5-pro" in env_text
    assert "LLM_FAST_CHAIN=gemini:gemini-3.5-flash-lite,openai:gpt-5-mini" in env_text
    assert [(p.name, p.model) for p in orch.llm.active_main] == [("openai", "gpt-6-luna"), ("gemini", "gemini-2.5-pro")]
    assert [(p.name, p.fast_model) for p in orch.llm.active_fast] == [("gemini", "gemini-3.5-flash-lite"), ("openai", "gpt-5-mini")]


def test_costs_include_current_spread_without_assuming_zero_for_missing_quotes(client):
    from backend.core.models import TickSnapshot, utc_now_ms
    c, _, orch = client
    c.portal.call(orch.db.connect)
    sym=orch.config.instruments.symbols[0]
    spec=orch.specs[sym]
    orch.config.paper.commission_per_lot=1.
    orch.config.paper.slippage_points=2.
    orch.ticks.pop(sym,None)
    assert orch.paper_costs(sym)["total_cost_per_lot"] is None
    tick=TickSnapshot(symbol=sym,bid=2000.,ask=2000.3,spread_points=30.,timestamp_ms=utc_now_ms())
    orch.ticks[sym]=tick
    row=next(r for r in c.get("/api/setup").json()["costs"]["symbols"] if r["symbol"]==sym)
    spread=.3/spec.tick_size*spec.tick_value
    slip=4*spec.point/spec.tick_size*spec.tick_value
    assert abs(row["spread_cost_per_lot"]-spread)<1e-6
    assert abs(row["total_cost_per_lot"]-(spread+1.+slip))<1e-6
    tick.timestamp_ms-=60000
    assert orch.paper_costs(sym)["total_cost_per_lot"] is None

def test_paper_capital_preserves_pnl_and_persists_without_resetting_learning(client):
    c,_,o=client
    c.portal.call(o.db.connect)
    o.paper_books['full'].equity=9990
    response=c.put('/api/setup/paper',json={'start_equity':100})
    assert response.status_code==200
    assert o.paper_books['full'].equity==90
    assert o.paper_books['veto'].equity==100
    assert c.get('/api/setup').json()['paper']['start_equity']==100
    assert 'start_equity: 100' in Path('config/local.yaml').read_text()
    assert c.put('/api/setup/paper',json={'start_equity':0}).status_code==422
    o.paper_books['full'].reviewing.add('XAUUSD')
    assert c.put('/api/setup/paper',json={'start_equity':200}).status_code==409
    assert o.config.paper.start_equity==100


def test_full_settings_ui_endpoints(client):
    c, _, orch = client
    c.portal.call(orch.db.connect)

    # 1. Extended exits (Profit Lock + max_hold_min + RL Exit)
    r_ex = c.put(
        "/api/setup/exits",
        json={
            "be_at_r": 1.25,
            "be_offset_r": 0.10,
            "trail_start_r": 1.65,
            "trail_dist_r": 0.75,
            "max_hold_min": 180,
            "rl_exit_enabled": False,
        },
    )
    assert r_ex.status_code == 200, r_ex.text
    assert orch.config.exits.be_at_r == 1.25
    assert orch.config.paper.max_hold_min == 180
    assert orch.config.ai.rl_exit_enabled is False

    # 2. Strategies toggle + SL/TP ATR mult
    r_st = c.put(
        "/api/setup/strategies",
        json={"strategies": {"tick_imbalance": {"enabled": False, "sl_atr_mult": 1.5}}},
    )
    assert r_st.status_code == 200, r_st.text
    assert orch.config.strategies["tick_imbalance"]["enabled"] is False
    assert orch.config.strategies["tick_imbalance"]["sl_atr_mult"] == 1.5
    assert c.put("/api/setup/strategies", json={"strategies": {"nonexistent": {"enabled": False}}}).status_code == 400

    # 3. Shields
    r_sh = c.put(
        "/api/setup/shields",
        json={"rollover_blackout_enabled": False, "shock_cooldown_minutes": 20, "friday_flatten_utc": "20:30"},
    )
    assert r_sh.status_code == 200, r_sh.text
    assert orch.shields.config.rollover_blackout_enabled is False
    assert orch.shields.config.shock_cooldown_minutes == 20

    # 4. Calibration & ML gates
    r_cal = c.put(
        "/api/setup/calibration",
        json={"ml_min_probability": 0.58, "train_window_bars": 40320, "oos_min_profit_factor": 1.15},
    )
    assert r_cal.status_code == 200, r_cal.text
    assert orch.config.ai.ml_min_probability == 0.58
    assert orch.config.evolution.train_window_bars == 40320

    # 5. Instruments
    r_inst = c.put("/api/setup/instruments", json={"entry_symbols": ["XAUUSD"], "order_ttl_ms": 2000})
    assert r_inst.status_code == 200, r_inst.text
    assert orch.config.instruments.entry_symbols == ["XAUUSD"]
    assert orch.config.instruments.order_ttl_ms == 2000
    assert c.put("/api/setup/instruments", json={"entry_symbols": ["FAKEUSD"]}).status_code == 400


def test_setup_changes_apply_live_without_restart(client):
    c, _, orch = client
    c.portal.call(orch.db.connect)

    # Calibration schedule mode & cadence wake scheduler event immediately & update gate.active_config
    orch._schedule_changed.clear()
    r_cal = c.put(
        "/api/setup/calibration",
        json={"schedule_mode": "custom_days", "schedule_custom_days": 3, "schedule_hour_utc": 2},
    )
    assert r_cal.status_code == 200, r_cal.text
    assert orch.config.evolution.schedule_mode == "custom_days"
    assert orch.config.evolution.schedule_custom_days == 3
    assert orch.gate.active_config.evolution.schedule_mode == "custom_days"
    assert r_cal.json()["evolution_schedule"]["mode"] == "custom_days"
    assert orch._schedule_changed.is_set()

    # Instruments order_ttl_ms propagates directly to IdempotentOrderStateMachine
    r_inst = c.put("/api/setup/instruments", json={"order_ttl_ms": 2500})
    assert r_inst.status_code == 200, r_inst.text
    assert orch.order_sm.order_ttl_ms == 2500
    assert orch.gate.active_config.instruments.order_ttl_ms == 2500

    # Filters min_samples propagates directly to FilterLearner
    r_flt = c.put("/api/setup/filters", json={"min_samples": 18})
    assert r_flt.status_code == 200, r_flt.text
    assert orch.filter_learner.min_samples == 18
    assert orch.gate.active_config.filters.min_samples == 18

