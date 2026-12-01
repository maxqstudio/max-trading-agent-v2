from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.core.config import save_local_config
from backend.core.models import BridgeSyncRequest, BridgeSyncResponse, ParameterPatch, TradingMode
from backend.core.safety import is_strong_token
from backend.core.security import apply_safe_patches, verify_bridge_token, verify_shared_token
from backend.engine.orchestrator import TradingOrchestrator


class RiskUpdateRequest(BaseModel):
    risk_per_trade_pct: float | None = None
    min_risk_pct: float | None = None
    max_risk_pct: float | None = None
    half_kelly_enabled: bool | None = None
    max_daily_drawdown_pct: float | None = None
    max_spread_atr_ratio: float | None = None
    max_cost_to_risk_ratio: float | None = None
    max_concurrent_positions: int | None = None
    max_usd_correlated_positions: int | None = None
    consecutive_loss_limit: int | None = None
    consecutive_loss_cooldown_min: int | None = None
    min_rr_ratio: float | None = None
    ml_min_probability: float | None = None
    rollover_blackout_enabled: bool | None = None
    news_blackout_enabled: bool | None = None
    friday_flatten_enabled: bool | None = None
    auto_promote_challenger: bool | None = None


class ModeUpdateRequest(BaseModel):
    trading_mode: TradingMode
    confirm_code: str = ""  # must be "LIVE" to switch into MT5_LIVE


class KillReleaseRequest(BaseModel):
    confirm_code: str = ""  # must be "RELEASE"


class RollbackRequest(BaseModel):
    version_id: str


class KillRequest(BaseModel):
    confirm_code: str = ""
    mode: str = "SOFT_PAUSE"  # SOFT_PAUSE | FLATTEN_KILL


def _allowed_origins(port: int) -> list[str]:
    # Only the dashboard served by this process (and the Vite dev server) may call the API
    # from a browser. Any other website you visit is refused by CORS preflight.
    return [
        f"http://127.0.0.1:{port}",
        f"http://localhost:{port}",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ]


def create_app(orchestrator: TradingOrchestrator) -> FastAPI:
    app = FastAPI(title="Max Trading Agent v2 API", version="2.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins(orchestrator.env.api_port),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT"],
        allow_headers=["Content-Type", "X-Control-Token"],
    )

    def require_bridge_token(x_bridge_token: str | None = Header(default=None)) -> None:
        if not verify_bridge_token(x_bridge_token, orchestrator.env.bridge_auth_token):
            raise HTTPException(status_code=401, detail="Invalid or missing X-Bridge-Token")

    def require_control_token(x_control_token: str | None = Header(default=None)) -> None:
        if not is_strong_token(orchestrator.env.control_api_token):
            raise HTTPException(
                status_code=503,
                detail="CONTROL_API_TOKEN is not set (or too weak) in .env — run setup_and_test.bat",
            )
        if not verify_shared_token(x_control_token, orchestrator.env.control_api_token):
            raise HTTPException(status_code=401, detail="Invalid or missing X-Control-Token")

    # Public: health only. Bridge: its own token. Everything else: control token.
    public = APIRouter(prefix="/api")
    bridge = APIRouter(prefix="/api")
    api = APIRouter(prefix="/api", dependencies=[Depends(require_control_token)])

    @public.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": orchestrator.gate.active_snapshot.version_id,
            "mode": orchestrator.config.app.trading_mode.value,
        }

    # --- Authenticated MT5 Zero-DLL Bridge ---
    @bridge.post("/bridge/sync", response_model=BridgeSyncResponse, dependencies=[Depends(require_bridge_token)])
    async def bridge_sync(payload: BridgeSyncRequest) -> BridgeSyncResponse:
        return await orchestrator.handle_bridge_sync(payload)

    # --- Live Cockpit State ---
    @api.get("/state")
    async def get_state() -> dict[str, Any]:
        snap = orchestrator.get_live_state_snapshot()
        snap["equity_curve"] = await orchestrator.db.list_equity_curve(limit=120)
        return snap

    @api.get("/signal-diagnostics")
    async def get_signal_diagnostics() -> dict[str, Any]:
        selected=orchestrator.config.instruments.entry_symbols
        frames=[row for row in orchestrator.signal_diagnostics if selected is None or row["symbol"] in selected]
        return {"frames":frames,"limit":200,
            "pipeline":"RAW -> RL1 -> ML (DL inputs) -> Risk -> final LLM veto -> Entry -> RL2",
            "training":"DL bars; ML weighted BACKTEST/PAPER/SHADOW/LIVE; RL online closed outcomes"}

    # --- AI Brain Deep Diagnostics ---
    @api.get("/brain")
    async def get_brain(symbol: str = "XAUUSD") -> dict[str, Any]:
        sym = symbol if symbol in orchestrator.specs else orchestrator.config.instruments.symbols[0]
        return {
            "symbol": sym,
            "bandit_matrix": orchestrator.bandit.get_matrix(sym),
            "rl_learning": {"source":"ONLINE_CLOSED_TRADES", "updates":len(orchestrator.online_rl_ids)},
            "dl_prediction": orchestrator.dl_preds.get(sym).model_dump() if sym in orchestrator.dl_preds else {},
            "dl_trained": orchestrator.dl_net.trained,
            "dl_val_acc": round(orchestrator.dl_net.last_val_accuracy, 4),
            "dl_val_loss_history": orchestrator.dl_net.val_loss_history[-25:],
            "ml_diagnostics": orchestrator.ml_labeler.diagnostics(),
            "ml_min_probability": orchestrator.config.ai.ml_min_probability,
            "rl_exit_grid": orchestrator.rl_exit.get_policy_grid(),
            "rl_mfe_capture_pct": orchestrator.rl_exit.avg_mfe_capture_pct,
            "bars": [b.model_dump() for b in list(orchestrator.bars.get(sym, ()))[-32:]],
        }

    # --- Daily Model Calibration & Version Snapshots ---
    @api.get("/evolution")
    async def get_evolution() -> dict[str, Any]:
        equity_curve = await orchestrator.db.list_equity_curve(limit=120)
        return {
            "running": orchestrator.evolution_running,
            "auto_promote": False,
            "active_snapshot": orchestrator.gate.active_snapshot.model_dump(mode="json"),
            "active_challenger": None,
            "snapshots": [s.model_dump(mode="json") for s in orchestrator.gate.snapshots],
            "challengers": [],
            "reflections": [],
            "dl_champion": {"trained": orchestrator.dl_net.trained, "val_acc": round(orchestrator.dl_net.last_val_accuracy, 4)},
            "ml_champion": {
                "trained": orchestrator.ml_labeler.trained,
                "samples": orchestrator.ml_labeler.n_samples,
                "brier_score": round(orchestrator.ml_labeler.brier_score, 4),
                "oos_accuracy": round(orchestrator.ml_labeler.oos_accuracy, 4),
            },
            "last_audit": orchestrator.last_research_audit,
            "equity_curve": equity_curve,
        }

    @api.post("/evolution/run")
    async def run_evolution() -> dict[str, Any]:
        return await orchestrator.run_evolution_cycle()

    @api.post("/evolution/rollback")
    async def rollback_champion(req: RollbackRequest) -> dict[str, Any]:
        restored = await orchestrator.rollback_champion(req.version_id, auto=False)
        if restored is None:
            raise HTTPException(status_code=404, detail=f"Snapshot {req.version_id} not found")
        return {"restored": restored.model_dump(mode="json")}

    # --- Trade Forensics & Analytics ---
    @api.get("/journal")
    async def get_journal(
        limit: int = 100,
        mode: str = "ALL",
        symbol: str | None = None,
    ) -> dict[str, Any]:
        # LIVE = real MT5 fills (demo or live account), PAPER = virtual SHADOW_ONLY fills,
        # SHADOW = challenger arena.
        from backend.engine.orchestrator import PAPER_BOOKS
        from backend.api.paper_routes import journal_mode_label
        from backend.engine.paper_cohorts import COHORTS, paper_category, paper_versions

        is_shadow = True if mode in ("SHADOW", "SHADOW_RAW") else (False if mode in ("LIVE", "PAPER", *[name.upper() for name in PAPER_BOOKS]) else None)
        sym = None if (not symbol or symbol == "ALL") else symbol
        trades = await orchestrator.db.list_trades(
            limit=limit,
            is_shadow=is_shadow,
            symbol=sym,
            version_ids=paper_versions("full" if mode in ("PAPER","FULL") else mode.lower())
                if mode in ("PAPER","FULL") or mode.lower() in PAPER_BOOKS else None,
            exclude_version_prefix="PAPER" if mode == "LIVE" else None,
            execution_origins=["MT5_DEMO","MT5_REAL"] if mode == "LIVE" else ["SIMULATOR"] if mode == "SIMULATOR" else ["UNKNOWN"] if mode == "LEGACY" else None,
        )
        if mode == "SHADOW":
            trades = [t for t in trades if not t.version_id.endswith("-raw")]
        elif mode == "SHADOW_RAW":
            trades = [t for t in trades if t.version_id.endswith("-raw")]

        # Hourly UTC expectancy breakdown
        hourly_r: dict[int, list[float]] = {h: [] for h in range(24)}
        for t in trades:
            hr = int((t.open_time % 86400) // 3600)
            hourly_r[hr].append(t.pnl_r)
        session_heatmap = [
            {
                "hour_utc": h,
                "trades": len(vals),
                "total_r": round(sum(vals), 3),
                "is_blackout": h in (22,),
            }
            for h, vals in hourly_r.items()
        ]
        return {
            "trades": [{**t.model_dump(mode="json"), "mode_label": journal_mode_label(t),
                "paper_components": {"ml":COHORTS[paper_category(t.version_id)][1],"dl":COHORTS[paper_category(t.version_id)][2]}
                    if paper_category(t.version_id) else None} for t in trades],
            "session_heatmap": session_heatmap,
        }

    # --- Risk, Shields & Broker Config ---
    @api.get("/config")
    async def get_config() -> dict[str, Any]:
        active = (
            set(orchestrator.config.instruments.entry_symbols)
            if orchestrator.config.instruments.entry_symbols is not None
            else None
        )
        return {
            "risk": orchestrator.config.risk.model_dump(),
            "shields": orchestrator.config.shields.model_dump(),
            "ai": orchestrator.config.ai.model_dump(),
            "auto_promote_challenger": orchestrator.config.app.auto_promote_challenger,
            "hard_guard": orchestrator.hard_guard.model_dump(),
            "symbol_specs": [
                s.model_dump() for s in orchestrator.specs.values()
                if active is None or s.symbol in active
            ],
            "llm_provider": ",".join(r.name for r in orchestrator.llm.active) or "deterministic",
            "telegram_configured": bool(orchestrator.env.telegram_bot_token and orchestrator.env.telegram_chat_id),
            "bridge_token_masked": ("..." + orchestrator.env.bridge_auth_token[-4:]) if orchestrator.env.bridge_auth_token else "(not set)",
            "live_trading_enabled": orchestrator.env.allow_live_trading,
        }

    @api.put("/config/risk")
    async def update_risk(req: RiskUpdateRequest) -> dict[str, Any]:
        patches: list[ParameterPatch] = []
        mapping = {
            "risk_per_trade_pct": "risk.risk_per_trade_pct",
            "max_daily_drawdown_pct": "risk.max_daily_drawdown_pct",
            "max_spread_atr_ratio": "risk.max_spread_atr_ratio",
            "max_cost_to_risk_ratio": "risk.max_cost_to_risk_ratio",
            "max_concurrent_positions": "risk.max_concurrent_positions",
            "max_usd_correlated_positions": "risk.max_usd_correlated_positions",
            "consecutive_loss_cooldown_min": "risk.consecutive_loss_cooldown_min",
            "ml_min_probability": "ai.ml_min_probability",
        }
        for field_name, cfg_path in mapping.items():
            val = getattr(req, field_name)
            if val is not None:
                patches.append(ParameterPatch(path=cfg_path, old_value=0.0, new_value=float(val), rationale="Operator update"))

        updated_cfg, applied = apply_safe_patches(orchestrator.config, patches)
        if req.min_risk_pct is not None:
            updated_cfg.risk.min_risk_pct = round(max(0.05, min(1.0, float(req.min_risk_pct))), 3)
        if req.max_risk_pct is not None:
            updated_cfg.risk.max_risk_pct = round(max(updated_cfg.risk.min_risk_pct, min(1.5, float(req.max_risk_pct))), 3)
        if req.half_kelly_enabled is not None:
            updated_cfg.risk.half_kelly_enabled = bool(req.half_kelly_enabled)
        if req.consecutive_loss_limit is not None:
            updated_cfg.risk.consecutive_loss_limit = max(1, min(10, int(req.consecutive_loss_limit)))
        if req.min_rr_ratio is not None:
            updated_cfg.risk.min_rr_ratio = round(max(1.0, min(4.0, float(req.min_rr_ratio))), 2)
        if req.rollover_blackout_enabled is not None:
            updated_cfg.shields.rollover_blackout_enabled = req.rollover_blackout_enabled
        if req.news_blackout_enabled is not None:
            updated_cfg.shields.news_blackout_enabled = req.news_blackout_enabled
        if req.friday_flatten_enabled is not None:
            updated_cfg.shields.friday_flatten_enabled = req.friday_flatten_enabled
        if req.auto_promote_challenger:
            raise HTTPException(status_code=400, detail="Champion promotion requires operator approval")

        orchestrator.apply_active_config(updated_cfg)
        orchestrator.gate.active_config = updated_cfg
        save_local_config("risk", updated_cfg.risk.model_dump())
        if req.ml_min_probability is not None:
            save_local_config("ai", updated_cfg.ai.model_dump())
        if any(x is not None for x in (req.rollover_blackout_enabled, req.news_blackout_enabled, req.friday_flatten_enabled)):
            save_local_config("shields", updated_cfg.shields.model_dump())
        return {"applied_patches": [p.model_dump() for p in applied], "risk": updated_cfg.risk.model_dump()}

    # --- Operator Controls (Mode, Pause, Shield Toggle, Manual Close, Two-Step Kill-Switch) ---
    @api.post("/control/mode")
    async def set_mode(req: ModeUpdateRequest) -> dict[str, Any]:
        if req.trading_mode == TradingMode.MT5_LIVE:
            if not orchestrator.env.allow_live_trading:
                raise HTTPException(
                    status_code=403,
                    detail="Real-money trading is disabled. Set ALLOW_LIVE_TRADING=true in .env and restart.",
                )
            if req.confirm_code.strip().upper() != "LIVE":
                raise HTTPException(status_code=400, detail="Must supply confirm_code='LIVE' to enter MT5_LIVE")
        orchestrator.config.app.trading_mode = req.trading_mode
        return {"trading_mode": orchestrator.config.app.trading_mode.value}

    @api.post("/control/pause")
    async def toggle_pause() -> dict[str, Any]:
        if orchestrator.risk.killed:
            raise HTTPException(status_code=409, detail="Kill switch is engaged — release it first (/api/control/kill/release)")
        orchestrator.risk.paused = not orchestrator.risk.paused
        return {"paused": orchestrator.risk.paused, "killed": orchestrator.risk.killed}

    @api.post("/control/kill/release")
    async def release_kill(req: KillReleaseRequest) -> dict[str, Any]:
        if req.confirm_code.strip().upper() != "RELEASE":
            raise HTTPException(status_code=400, detail="Must supply confirm_code='RELEASE'")
        orchestrator.release_kill_switch()
        return {"killed": False, "paused": orchestrator.risk.paused}

    @api.post("/control/shield-toggle")
    async def toggle_shield_override() -> dict[str, Any]:
        orchestrator.shields.manual_shock_override = not orchestrator.shields.manual_shock_override
        return {"manual_shield_override": orchestrator.shields.manual_shock_override}

    @api.post("/control/kill")
    async def emergency_kill(req: KillRequest) -> dict[str, Any]:
        if req.mode == "SOFT_PAUSE":
            orchestrator.risk.paused = True
            return {"status": "paused"}
        if req.confirm_code.strip().upper() != "KILL":
            raise HTTPException(status_code=400, detail="Must supply confirm_code='KILL' for FLATTEN_KILL")
        await orchestrator.trigger_flatten_all("DASHBOARD_KILL_SWITCH")
        return {"status": "killed"}

    @api.post("/control/close/{ticket}")
    async def manual_close(ticket: int) -> dict[str, Any]:
        ok = await orchestrator.trigger_manual_close(ticket)
        if not ok:
            raise HTTPException(status_code=404, detail="Position ticket not found")
        return {"closing_ticket": ticket}

    # --- LLM providers (Claude first). Keys are shown masked; they are only ever set in .env ---
    @api.get("/llm/status")
    async def llm_status() -> dict[str, Any]:
        return {
            **orchestrator.llm.status(),
            "last_reflection_error": orchestrator.reflector.last_error,
            "supervisor": orchestrator.supervisor.status(),
        }

    @api.post("/llm/test")
    async def llm_test() -> dict[str, Any]:
        from backend.llm.base import LLMRequest

        results = []
        for rp in orchestrator.llm.active:
            single = type(orchestrator.llm)(resolved=[rp], factory=orchestrator.llm.factory)
            req = LLMRequest(
                task="ping",
                system="You are a connectivity check. Answer with the JSON requested.",
                user='Reply with {"ok": true}.',
                schema={"type": "object", "additionalProperties": False, "required": ["ok"], "properties": {"ok": {"type": "boolean"}}},
                timeout_s=20.0,
                max_tokens=1000,
                effort="low",
            )
            try:
                res, _ = await single.complete(req)
                results.append({"provider": rp.name, "ok": True, "model": res.model, "latency_ms": res.latency_ms})
            except Exception as exc:
                results.append({"provider": rp.name, "ok": False, "error": str(exc)[:300]})
        return {"results": results}

    @api.post("/demo/signal")
    async def demo_signal(symbol: str = "XAUUSD") -> dict[str, Any]:
        return await orchestrator.force_demo_signal(symbol)

    from backend.api.setup_routes import register_setup_routes

    register_setup_routes(api, orchestrator)
    from backend.api.paper_routes import register_paper_routes

    register_paper_routes(api, orchestrator)
    from backend.api.research_routes import register_research_routes

    register_research_routes(api, orchestrator)
    from backend.api.report_routes import register_report_routes

    register_report_routes(api, orchestrator)
    from backend.api.governor_routes import register_governor_routes

    register_governor_routes(api, orchestrator)
    app.include_router(public)
    app.include_router(bridge)
    app.include_router(api)

    # --- WebSocket Real-Time Telemetry Stream (control token via ?token=) ---
    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket, token: str | None = Query(default=None)) -> None:
        if not verify_shared_token(token, orchestrator.env.control_api_token):
            await websocket.close(code=4401)
            return
        await websocket.accept()
        orchestrator.ws_clients.add(websocket)
        try:
            await websocket.send_json(orchestrator.get_live_state_snapshot())
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            orchestrator.ws_clients.discard(websocket)
        except Exception:
            orchestrator.ws_clients.discard(websocket)

    # Serve built frontend bundle on same port if available
    dist_dir = Path("frontend/dist")
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app
