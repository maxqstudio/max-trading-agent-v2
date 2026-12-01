"""Statistical Strategy & Risk-Throttle Governor API routes (zero-LLM, behind X-Control-Token)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.core.config import save_local_config
from backend.engine.orchestrator import TradingOrchestrator


class GovernorConfigRequest(BaseModel):
    enabled: bool | None = None
    min_trades_demote: int | None = Field(default=None, ge=5, le=200)
    demote_pf_below: float | None = Field(default=None, ge=0.3, le=1.2)
    demote_exp_below: float | None = Field(default=None, ge=-0.5, le=0.1)
    demote_max_dd_pct: float | None = Field(default=None, ge=2.0, le=30.0)
    min_trades_promote: int | None = Field(default=None, ge=5, le=200)
    promote_pf_above: float | None = Field(default=None, ge=0.95, le=2.5)
    promote_exp_above: float | None = Field(default=None, ge=0.0, le=0.5)
    promote_max_dd_pct: float | None = Field(default=None, ge=1.0, le=20.0)
    cooldown_hours: int | None = Field(default=None, ge=0, le=336)
    probation_trades: int | None = Field(default=None, ge=0, le=50)
    probation_risk_mult: float | None = Field(default=None, ge=0.1, le=1.0)
    risk_throttle_enabled: bool | None = None
    throttle_dd_pct: float | None = Field(default=None, ge=1.0, le=15.0)
    shadow_watch_dd_pct: float | None = Field(default=None, ge=2.0, le=25.0)
    throttle_recover_dd_pct: float | None = Field(default=None, ge=0.2, le=10.0)
    rolling_window_trades: int | None = Field(default=None, ge=10, le=100)


class ForceStateRequest(BaseModel):
    state: Literal["ACTIVE", "PROBATION", "SHADOW_ONLY"]


def register_governor_routes(api: APIRouter, orch: TradingOrchestrator) -> None:
    @api.get("/governor")
    async def get_governor() -> dict[str, Any]:
        return orch.governor.view(orch.config.strategies)

    @api.put("/governor/config")
    async def put_governor_config(req: GovernorConfigRequest) -> dict[str, Any]:
        changes = req.model_dump(exclude_none=True)
        if changes:
            orch.config.governor = orch.config.governor.model_copy(update=changes)
            orch.apply_active_config(orch.config)
            save_local_config("governor", orch.config.governor.model_dump())
        return orch.governor.view(orch.config.strategies)

    @api.post("/governor/strategy/{strategy_id}/state")
    async def force_strategy_state(strategy_id: str, req: ForceStateRequest) -> dict[str, Any]:
        if strategy_id not in orch.config.strategies:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy_id}")
        ev = orch.governor.force_strategy_state(strategy_id, req.state)
        await orch._handle_governor_events([ev])
        return orch.governor.view(orch.config.strategies)

    @api.post("/governor/evaluate-oos")
    async def evaluate_from_oos() -> dict[str, Any]:
        audit = orch.last_research_audit or await orch.db.get_kv("last_research_audit")
        by_strat = ((audit or {}).get("oos_backtest") or {}).get("by_strategy") or []
        if not by_strat:
            raise HTTPException(status_code=400, detail="No OOS audit found yet — run Calibrate & Audit first")
        evs = orch.governor.evaluate_from_oos(by_strat, audit_utc=str((audit or {}).get("generated_utc") or ""))
        await orch._save_governor()
        if evs:
            await orch._handle_governor_events(evs)
        return {
            "transitions": len(evs),
            "governor": orch.governor.view(orch.config.strategies),
        }

    @api.post("/governor/reset")
    async def reset_governor() -> dict[str, Any]:
        orch.governor.reset_all()
        await orch._save_governor()
        return orch.governor.view(orch.config.strategies)
