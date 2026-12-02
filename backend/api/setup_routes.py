"""Dashboard Setup page: AI providers, Claude supervisor, MT5 info. All behind X-Control-Token.

- API keys go only to the local `.env` and are only ever returned masked (last 4 characters).
- Supervisor settings go to `config/local.yaml` (git-ignored).
- Live trading cannot be unlocked here: ALLOW_LIVE_TRADING stays a manual `.env` edit.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.core.config import save_local_config
from backend.core.env_file import EnvWriteError, update_env_file
from backend.engine.orchestrator import TradingOrchestrator
from backend.features.timeframe import normalize_timeframe, timeframe_profile
from dataclasses import replace

from backend.llm.base import LLMRequest
from backend.llm.models_catalog import ModelListError, list_models
from backend.llm.presets import DEFAULT_CHAIN, PRESETS
from backend.llm.settings import _merged_env, load_chain, load_model_chains, parse_chain, parse_model_chain, resolve_provider


class ProviderUpdate(BaseModel):
    api_key: str | None = Field(default=None, max_length=500)  # None/"" = keep the current key
    clear_key: bool = False
    model: str | None = Field(default=None, max_length=200)  # "" = back to the preset default
    fallback_models: list[str] | None = Field(default=None, max_length=10)
    fast_model: str | None = Field(default=None, max_length=200)
    base_url: str | None = Field(default=None, max_length=300)


class LLMSetupRequest(BaseModel):
    chain: list[str] = Field(default_factory=list, max_length=12)
    providers: dict[str, ProviderUpdate] = Field(default_factory=dict)
    main_chain: list[str] | None = Field(default=None, max_length=20)
    fast_chain: list[str] | None = Field(default=None, max_length=20)


class LLMTestRequest(BaseModel):
    provider: str | None = None
    model: str | None = Field(default=None, max_length=200)
    api_key: str | None = Field(default=None, max_length=500)  # optional: test a key before saving it
    base_url: str | None = Field(default=None, max_length=300)


class ModelListRequest(BaseModel):
    provider: str
    api_key: str | None = Field(default=None, max_length=500)  # optional: try a key before saving it
    base_url: str | None = Field(default=None, max_length=300)


class SupervisorSetupRequest(BaseModel):
    enabled: bool | None = None
    mode: Literal["periodic", "hybrid", "per_trade"] | None = None
    brief_interval_min: int | None = Field(default=None, ge=1, le=240)
    timeout_s: float | None = Field(default=None, ge=1.0, le=60.0)
    use_fast_model: bool | None = None
    effort: Literal["low", "medium", "high"] | None = None
    on_unavailable: Literal["block", "allow"] | None = None
    max_calls_per_hour: int | None = Field(default=None, ge=1, le=3600)
    daily_budget_usd: float | None = Field(default=None, ge=0.0, le=500.0)
    max_price_drift_atr: float | None = Field(default=None, ge=0.0, le=2.0)
    review_in_shadow: bool | None = None


class ExitSetupRequest(BaseModel):
    model_config = {"extra": "forbid"}
    be_at_r: float | None = Field(default=None, ge=0.1, le=3.0)
    be_offset_r: float | None = Field(default=None, ge=0.0, le=0.5)
    trail_start_r: float | None = Field(default=None, ge=0.2, le=5.0)
    trail_dist_r: float | None = Field(default=None, ge=0.05, le=3.0)
    max_hold_min: int | None = Field(default=None, ge=15, le=480)
    rl_exit_enabled: bool | None = None
    rl_exit_be_trigger_r: float | None = Field(default=None, ge=0.2, le=3.0)
    rl_exit_trail_trigger_r: float | None = Field(default=None, ge=0.4, le=4.0)
    rl_exit_partial_trigger_r: float | None = Field(default=None, ge=0.5, le=5.0)


class StrategyItemUpdate(BaseModel):
    enabled: bool | None = None
    sl_atr_mult: float | None = Field(default=None, ge=0.5, le=5.0)
    tp_atr_mult: float | None = Field(default=None, ge=0.8, le=8.0)


class StrategiesSetupRequest(BaseModel):
    strategies: dict[str, StrategyItemUpdate] = Field(default_factory=dict)


class ShieldsSetupRequest(BaseModel):
    rollover_blackout_enabled: bool | None = None
    rollover_start_utc: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$")
    rollover_end_utc: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$")
    news_blackout_enabled: bool | None = None
    news_buffer_minutes: int | None = Field(default=None, ge=0, le=240)
    spread_anomaly_multiplier: float | None = Field(default=None, ge=1.2, le=10.0)
    shock_bar_atr_multiplier: float | None = Field(default=None, ge=1.5, le=10.0)
    shock_cooldown_minutes: int | None = Field(default=None, ge=1, le=120)
    friday_flatten_enabled: bool | None = None
    friday_flatten_utc: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$")


class CalibrationSetupRequest(BaseModel):
    ml_min_probability: float | None = Field(default=None, ge=0.40, le=0.85)
    schedule_mode: Literal["daily", "weekly", "monthly", "custom_days"] | None = None
    schedule_weekday_utc: int | None = Field(default=None, ge=0, le=6)
    schedule_hour_utc: int | None = Field(default=None, ge=0, le=23)
    schedule_custom_days: int | None = Field(default=None, ge=1, le=30)
    schedule_interval_minutes: int | None = Field(default=None, ge=60, le=10080)
    train_window_bars: int | None = Field(default=None, ge=2000, le=80640)
    recency_half_life_days: float | None = Field(default=None, ge=1.0, le=30.0)
    dl_min_oos_gain: float | None = Field(default=None, ge=0.001, le=0.05)
    ml_min_oos_gain: float | None = Field(default=None, ge=0.001, le=0.05)
    oos_min_profit_factor: float | None = Field(default=None, ge=0.80, le=2.0)
    oos_max_drawdown_pct: float | None = Field(default=None, ge=1.0, le=25.0)
    monte_carlo_p95_max_dd_pct: float | None = Field(default=None, ge=2.0, le=40.0)


class InstrumentsSetupRequest(BaseModel):
    entry_symbols: list[str] | None = Field(default=None, min_length=1, max_length=12)
    primary_timeframe: Literal["M1", "M5", "M15"] | None = None
    order_ttl_ms: int | None = Field(default=None, ge=300, le=10000)


class FilterSetupRequest(BaseModel):
    htf_mode: Literal["off", "on", "auto"] | None = None
    htf_timeframe: Literal["M15", "H1", "BOTH"] | None = None
    trend_strategies_require_htf: bool | None = None
    block_breakout_in_ranging: bool | None = None
    session_mode: Literal["off", "on", "auto"] | None = None
    blocked_sessions: list[Literal["asia", "london", "overlap", "newyork", "late"]] | None = None
    ichimoku_mode: Literal["off", "on", "auto"] | None = None
    ichimoku_threshold: Literal[2, 3, 4] | None = None
    min_samples: int | None = Field(default=None, ge=10, le=1000)
    news_enabled: bool | None = None
    news_buffer_minutes: int | None = Field(default=None, ge=0, le=240)


class PaperCapitalRequest(BaseModel):
    start_equity: float = Field(gt=0, le=1_000_000_000, allow_inf_nan=False)


class CostSetupRequest(BaseModel):
    # null = automatic (learned from closed MT5 trades, symbol default until then)
    commission_per_lot: float | None = Field(default=None, ge=0.0, le=200.0)
    slippage_points: float | None = Field(default=None, ge=0.0, le=500.0)


def _mask(key: str) -> str:
    return f"...{key[-4:]}" if len(key) >= 8 else ("(set)" if key else "")


def register_setup_routes(api: APIRouter, orch: TradingOrchestrator, env_path: str | Path = ".env") -> None:
    env_path = Path(env_path)

    def llm_view() -> dict[str, Any]:
        env = _merged_env(env_path)
        chain = parse_chain(env)
        live_stats = {c["provider"]: c["stats"] for c in orch.llm.status()["chain"]}
        providers = []
        for name, preset in PRESETS.items():
            rp = resolve_provider(name, env)
            assert rp is not None
            up = name.upper()
            providers.append({
                "name": name,
                "label": preset.label,
                "note": preset.note,
                "key_url": preset.key_url,
                "needs_key": preset.needs_key,
                "in_chain": name in chain,
                "order": chain.index(name) if name in chain else None,
                "configured": rp.configured,
                "api_key_masked": _mask(rp.api_key),
                "model": rp.model,
                "fast_model": rp.fast_model,
                "base_url": rp.base_url,
                "fallback_models": list(rp.fallback_models),
                "default_model": preset.default_model,
                "default_fast_model": preset.fast_model or preset.default_model,
                "default_base_url": preset.base_url,
                "stats": live_stats.get(name, {}),
                # Values set as real environment variables win over .env, so the UI can't change them.
                "locked_by_environment": [
                    f for f in ("API_KEY", "MODEL", "FAST_MODEL", "BASE_URL", "FALLBACK_MODELS") if f"{up}_{f}" in os.environ
                ],
            })
        explicit_main = [f"{p}:{m}" for p, m in parse_model_chain(env.get("LLM_MAIN_CHAIN"))]
        explicit_fast = [f"{p}:{m}" for p, m in parse_model_chain(env.get("LLM_FAST_CHAIN"))]
        # If no explicit cross-provider chain saved yet, derive initial display from configured providers
        by_name = {p["name"]: p for p in providers}
        default_main = [f"{n}:{by_name[n]['model']}" for n in chain if n in by_name and by_name[n]["configured"]]
        default_fast = [f"{n}:{by_name[n]['fast_model']}" for n in chain if n in by_name and by_name[n]["configured"]]
        return {
            "chain": chain,
            "main_chain": explicit_main or default_main,
            "fast_chain": explicit_fast or default_fast,
            "default_chain": list(DEFAULT_CHAIN),
            "chain_locked_by_environment": "LLM_PROVIDER_CHAIN" in os.environ,
            "providers": providers,
            "active": orch.llm_brief(),
        }

    def supervisor_view() -> dict[str, Any]:
        return {**orch.config.supervisor.model_dump(), "status": orch.supervisor.status()}

    def active_symbols() -> list[str]:
        return (
            list(orch.config.instruments.entry_symbols)
            if orch.config.instruments.entry_symbols is not None
            else list(orch.config.instruments.symbols)
        )

    def mt5_view() -> dict[str, Any]:
        return {
            "bridge_connected": bool(orch.last_bridge_sync_ms) and orch.get_live_state_snapshot()["bridge_connected"],
            "bridge_url": "http://127.0.0.1:8765/api/bridge/sync",
            "bridge_token_masked": _mask(orch.env.bridge_auth_token),
            "symbols": active_symbols(),
            "account_is_demo": orch.account.is_demo,
            "account_currency": orch.account.currency,
        }

    def costs_view() -> dict[str, Any]:
        p = orch.config.paper
        return {
            "manual": {"commission_per_lot": p.commission_per_lot, "slippage_points": p.slippage_points},
            "symbols": [orch.paper_costs(s) for s in active_symbols()],
        }

    def safety_view() -> dict[str, Any]:
        return {
            "trading_mode": orch.config.app.trading_mode.value,
            "live_trading_enabled": orch.env.allow_live_trading,
            "entry_block_reason": orch.entry_block_reason(),
            "how_to_enable_live": "Set ALLOW_LIVE_TRADING=true in .env by hand and restart. It cannot be changed here.",
        }

    @api.get("/setup")
    async def get_setup() -> dict[str, Any]:
        return {
            "llm": llm_view(),
            "supervisor": supervisor_view(),
            "mt5": mt5_view(),
            "safety": safety_view(),
            "costs": costs_view(),
            "filters": orch.filters_view(),
            "exits": orch.config.exits.model_dump(),
            "strategies": orch.config.strategies,
            "shields": orch.config.shields.model_dump(),
            "ai": orch.config.ai.model_dump(),
            "evolution": orch.config.evolution.model_dump(),
            "evolution_schedule": orch.calibration_schedule_info(),
            "instruments": orch.config.instruments.model_dump(),
            "paper": {
                "start_equity": orch.config.paper.start_equity,
                "max_hold_min": orch.config.paper.max_hold_min,
                "enabled": orch.config.paper.enabled,
            },
        }

    @api.put("/setup/filters")
    async def put_filters(req: FilterSetupRequest) -> dict[str, Any]:
        changes = req.model_dump(exclude_none=True)
        news_enabled = changes.pop("news_enabled", None)
        news_buffer = changes.pop("news_buffer_minutes", None)
        orch.config.filters = orch.config.filters.model_copy(update=changes)
        save_local_config("filters", orch.config.filters.model_dump())
        if news_enabled is not None or news_buffer is not None:
            sh = orch.config.shields  # shared with the live MarketShields: change it in place
            if news_enabled is not None:
                sh.news_blackout_enabled = news_enabled
            if news_buffer is not None:
                sh.news_buffer_minutes = news_buffer
            save_local_config("shields", sh.model_dump())
        orch.apply_active_config(orch.config)
        return orch.filters_view()

    @api.put("/setup/paper")
    async def put_paper_capital(req: PaperCapitalRequest) -> dict[str, Any]:
        if any(book.positions or book.reviewing for book in orch.paper_books.values()):
            raise HTTPException(status_code=409, detail="Close paper positions and wait for pending reviews before changing capital")
        delta = req.start_equity-orch.config.paper.start_equity
        if any(book.equity+delta<=0 for book in orch.paper_books.values()):
            raise HTTPException(status_code=400, detail="Capital is below accumulated paper losses; choose a larger capital or reset paper books first")
        orch.config.paper = orch.config.paper.model_copy(update={"start_equity":req.start_equity})
        for book in orch.paper_books.values():
            book.equity=round(book.equity+delta,2)
            book.day_start=round(book.day_start+delta,2)
        save_local_config("paper",orch.config.paper.model_dump())
        orch.apply_active_config(orch.config)
        await orch._save_paper()
        if orch.governor.peak_equity > 0:
            orch.governor.peak_equity = max(req.start_equity, orch.governor.peak_equity + delta)
            orch.governor.update_account_equity(orch.governor.current_equity + delta if orch.governor.current_equity > 0 else req.start_equity)
            await orch._save_governor()
        return {"start_equity":orch.config.paper.start_equity}

    @api.put("/setup/costs")
    async def put_costs(req: CostSetupRequest) -> dict[str, Any]:
        orch.config.paper = orch.config.paper.model_copy(
            update={"commission_per_lot": req.commission_per_lot, "slippage_points": req.slippage_points}
        )
        save_local_config("paper", orch.config.paper.model_dump())
        orch.apply_active_config(orch.config)
        return costs_view()

    @api.put("/setup/llm")
    async def put_llm(req: LLMSetupRequest) -> dict[str, Any]:
        unknown = [n for n in [*req.chain, *req.providers] if n not in PRESETS]
        if unknown:
            raise HTTPException(status_code=400, detail=f"Unknown provider(s): {', '.join(unknown)}")
        chain = list(dict.fromkeys(req.chain))
        updates: dict[str, str | None] = {"LLM_PROVIDER_CHAIN": ",".join(chain) if chain else "off"}
        for name, pu in req.providers.items():
            up = name.upper()
            if pu.clear_key:
                updates[f"{up}_API_KEY"] = None
            elif pu.api_key and pu.api_key.strip():
                updates[f"{up}_API_KEY"] = pu.api_key.strip()
            for field, suffix in (("model", "MODEL"), ("fast_model", "FAST_MODEL"), ("base_url", "BASE_URL")):
                val = getattr(pu, field)
                if val is not None:
                    updates[f"{up}_{suffix}"] = val.strip() or None  # empty = back to preset default
            if pu.fallback_models is not None:
                fb = [m.strip() for m in pu.fallback_models if m.strip()]
                updates[f"{up}_FALLBACK_MODELS"] = ",".join(dict.fromkeys(fb)) or None
        for env_key, raw_list in (("LLM_MAIN_CHAIN", req.main_chain), ("LLM_FAST_CHAIN", req.fast_chain)):
            if raw_list is None:
                continue
            cleaned: list[str] = []
            for entry in raw_list:
                if ":" not in entry:
                    raise HTTPException(status_code=400, detail=f"Invalid model chain entry: {entry!r} (expected provider:model)")
                p_name, m_id = entry.split(":", 1)
                p_name, m_id = p_name.strip().lower(), m_id.strip()
                if p_name not in PRESETS:
                    raise HTTPException(status_code=400, detail=f"Unknown provider in chain: {p_name}")
                if m_id and f"{p_name}:{m_id}" not in cleaned:
                    cleaned.append(f"{p_name}:{m_id}")
            updates[env_key] = ",".join(cleaned) if cleaned else None
        try:
            update_env_file(env_path, updates)
        except EnvWriteError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        mc, fc = load_model_chains(env_path)
        orch.llm.reload(load_chain(env_path), main_chain=mc, fast_chain=fc)
        return {"saved": sorted(k for k in updates if not k.endswith("_API_KEY")) + (
            ["API key(s)"] if any(k.endswith("_API_KEY") for k in updates) else []), "llm": llm_view()}

    @api.post("/setup/llm/models")
    async def models(req: ModelListRequest) -> dict[str, Any]:
        rp = resolve_provider(req.provider, _merged_env(env_path)) if req.provider in PRESETS else None
        if rp is None:
            raise HTTPException(status_code=400, detail="Unknown provider")
        if req.api_key and req.api_key.strip():
            rp = replace(rp, api_key=req.api_key.strip())
        if req.base_url and req.base_url.strip():
            rp = replace(rp, base_url=req.base_url.strip().rstrip("/"))
        if rp.preset.needs_key and not rp.api_key:
            raise HTTPException(status_code=400, detail="Enter an API key first")
        try:
            found = await list_models(rp)
        except ModelListError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None
        return {"provider": rp.name, "models": found}

    @api.post("/setup/llm/test")
    async def test_llm(req: LLMTestRequest) -> dict[str, Any]:
        targets = [r for r in load_chain(env_path) if r.configured]
        if req.provider:
            rp = resolve_provider(req.provider, _merged_env(env_path)) if req.provider in PRESETS else None
            if rp is None:
                raise HTTPException(status_code=400, detail="Unknown provider")
            if req.api_key and req.api_key.strip():
                rp = replace(rp, api_key=req.api_key.strip())
            if req.base_url and req.base_url.strip():
                rp = replace(rp, base_url=req.base_url.strip().rstrip("/"))
            if req.model and req.model.strip():
                rp = replace(rp, model=req.model.strip(), fast_model=req.model.strip())
            targets = [rp]
        results = []
        for rp in targets:
            if not rp.configured:
                results.append({"provider": rp.name, "ok": False, "error": "API key not set"})
                continue
            single = type(orch.llm)(resolved=[rp], factory=orch.llm.factory)
            ping = LLMRequest(
                task="ping",
                system="You are a connectivity check. Answer with the JSON requested.",
                user='Reply with {"ok": true}.',
                schema={"type": "object", "additionalProperties": False, "required": ["ok"], "properties": {"ok": {"type": "boolean"}}},
                timeout_s=20.0,
                fast=True,
                max_tokens=1000,
                effort="low",
            )
            try:
                res, _ = await single.complete(ping)
                results.append({"provider": rp.name, "ok": True, "model": res.model, "latency_ms": round(res.latency_ms)})
            except Exception as exc:  # noqa: BLE001
                results.append({"provider": rp.name, "ok": False, "error": str(exc)[:300]})
        return {"results": results}

    @api.put("/setup/exits")
    async def put_exits(req: ExitSetupRequest) -> dict[str, Any]:
        exit_updates = {
            k: v
            for k, v in {
                "be_at_r": req.be_at_r,
                "be_offset_r": req.be_offset_r,
                "trail_start_r": req.trail_start_r,
                "trail_dist_r": req.trail_dist_r,
            }.items()
            if v is not None
        }
        if exit_updates:
            orch.config.exits = orch.config.exits.model_copy(update=exit_updates)
            save_local_config("exits", orch.config.exits.model_dump())
        if req.max_hold_min is not None:
            orch.config.paper = orch.config.paper.model_copy(update={"max_hold_min": req.max_hold_min})
            save_local_config("paper", orch.config.paper.model_dump())
        ai_updates = {
            k: v
            for k, v in {
                "rl_exit_enabled": req.rl_exit_enabled,
                "rl_exit_be_trigger_r": req.rl_exit_be_trigger_r,
                "rl_exit_trail_trigger_r": req.rl_exit_trail_trigger_r,
                "rl_exit_partial_trigger_r": req.rl_exit_partial_trigger_r,
            }.items()
            if v is not None
        }
        if ai_updates:
            orch.config.ai = orch.config.ai.model_copy(update=ai_updates)
            save_local_config("ai", orch.config.ai.model_dump())
        orch.apply_active_config(orch.config)
        return {
            "exits": orch.config.exits.model_dump(),
            "paper": {"start_equity": orch.config.paper.start_equity, "max_hold_min": orch.config.paper.max_hold_min},
            "ai": orch.config.ai.model_dump(),
        }

    @api.put("/setup/strategies")
    async def put_strategies(req: StrategiesSetupRequest) -> dict[str, Any]:
        updated = {k: dict(v) for k, v in orch.config.strategies.items()}
        for sid, patch in req.strategies.items():
            if sid not in updated:
                raise HTTPException(status_code=400, detail=f"Unknown strategy: {sid}")
            if patch.enabled is not None:
                updated[sid]["enabled"] = bool(patch.enabled)
            if patch.sl_atr_mult is not None and "sl_atr_mult" in updated[sid]:
                updated[sid]["sl_atr_mult"] = round(float(patch.sl_atr_mult), 2)
            if patch.tp_atr_mult is not None and "tp_atr_mult" in updated[sid]:
                updated[sid]["tp_atr_mult"] = round(float(patch.tp_atr_mult), 2)
        orch.config.strategies = updated
        orch.apply_active_config(orch.config)
        save_local_config("strategies", updated)
        return {"strategies": updated}

    @api.put("/setup/shields")
    async def put_shields(req: ShieldsSetupRequest) -> dict[str, Any]:
        changes = req.model_dump(exclude_none=True)
        sh = orch.config.shields
        for k, v in changes.items():
            setattr(sh, k, v)
        orch.apply_active_config(orch.config)
        save_local_config("shields", sh.model_dump())
        return {"shields": sh.model_dump()}

    @api.put("/setup/calibration")
    async def put_calibration(req: CalibrationSetupRequest) -> dict[str, Any]:
        changes = req.model_dump(exclude_none=True)
        ml_prob = changes.pop("ml_min_probability", None)
        if ml_prob is not None:
            orch.config.ai = orch.config.ai.model_copy(update={"ml_min_probability": round(float(ml_prob), 3)})
            save_local_config("ai", orch.config.ai.model_dump())
        if changes:
            orch.config.evolution = orch.config.evolution.model_copy(update=changes)
            save_local_config("evolution", orch.config.evolution.model_dump())
        orch.apply_active_config(orch.config)
        if any(
            k in changes
            for k in (
                "schedule_mode",
                "schedule_weekday_utc",
                "schedule_hour_utc",
                "schedule_custom_days",
                "schedule_interval_minutes",
            )
        ):
            orch.notify_schedule_changed()
        return {
            "ai": orch.config.ai.model_dump(),
            "evolution": orch.config.evolution.model_dump(),
            "evolution_schedule": orch.calibration_schedule_info(),
        }

    @api.put("/setup/instruments")
    async def put_instruments(req: InstrumentsSetupRequest) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        if req.entry_symbols is not None:
            allowed = set(orch.config.instruments.symbols)
            cleaned = [s.strip().upper() for s in req.entry_symbols if s.strip().upper() in allowed]
            if not cleaned:
                raise HTTPException(status_code=400, detail="Select at least one valid symbol")
            updates["entry_symbols"] = list(dict.fromkeys(cleaned))
        if req.primary_timeframe is not None:
            updates["primary_timeframe"] = req.primary_timeframe
        if req.order_ttl_ms is not None:
            updates["order_ttl_ms"] = int(req.order_ttl_ms)
        old_tf = normalize_timeframe(orch.config.instruments.primary_timeframe)
        if updates:
            orch.config.instruments = orch.config.instruments.model_copy(update=updates)
            new_tf = normalize_timeframe(orch.config.instruments.primary_timeframe)
            if new_tf != old_tf:
                prof = timeframe_profile(new_tf)
                orch.config.governor = orch.config.governor.model_copy(
                    update={
                        "min_trades_demote": prof["gov_min_demote"],
                        "min_trades_promote": prof["gov_min_promote"],
                        "probation_trades": prof["gov_probation_trades"],
                        "rolling_window_trades": prof["gov_rolling_window"],
                    }
                )
                orch.config.filters = orch.config.filters.model_copy(update={"min_samples": prof["filter_min_samples"]})
                orch.config.evolution = orch.config.evolution.model_copy(update={"oos_min_trades": prof["oos_min_trades"]})
                orch.config.paper = orch.config.paper.model_copy(update={"max_hold_min": prof["max_hold_min"]})
                save_local_config("governor", orch.config.governor.model_dump())
                save_local_config("filters", orch.config.filters.model_dump())
                save_local_config("evolution", orch.config.evolution.model_dump())
                save_local_config("paper", orch.config.paper.model_dump())
            orch.apply_active_config(orch.config)
            save_local_config("instruments", orch.config.instruments.model_dump())
        return {"instruments": orch.config.instruments.model_dump(), "mt5": mt5_view()}

    @api.put("/setup/supervisor")
    async def put_supervisor(req: SupervisorSetupRequest) -> dict[str, Any]:
        changes = req.model_dump(exclude_none=True)
        new = orch.config.supervisor.model_copy(update=changes)
        orch.config.supervisor = new
        orch.apply_active_config(orch.config)
        save_local_config("supervisor", new.model_dump())
        return {"supervisor": supervisor_view()}

    @api.post("/setup/supervisor/brief")
    async def refresh_supervisor_brief() -> dict[str, Any]:
        await orch.refresh_supervisor_brief(force=True)
        return {"supervisor": supervisor_view()}
