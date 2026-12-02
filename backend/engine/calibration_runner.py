"""Daily ML + DL calibration runner, CSV history importer, and Research Lab status helpers.

Extracted from ``TradingOrchestrator`` so calibration orchestration, OOS safety gating,
and offline audit telemetry live in one focused, easy-to-read module.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from backend.core.models import DecisionEvent, TradingMode, utc_now_ms
from backend.evolution.optimizer import evaluate_calibration_safety
from backend.evolution.pretrain import build_training_audit, parse_mt5_csv_text
from backend.features.timeframe import normalize_timeframe, resample_m1_bars, timeframe_minutes, timeframe_profile

if TYPE_CHECKING:
    from backend.engine.orchestrator import TradingOrchestrator


async def run_calibration_cycle(
    orch: TradingOrchestrator,
    *,
    window_bars: int | None = None,
    research: bool = False,
    dry_run: bool = False,
    persist_audit: bool = True,
) -> dict[str, Any]:
    """Replay bars, run Purged DL+ML calibration, and auto-activate models that pass OOS & safety gates."""
    if orch.evolution_running:
        return {"status": "already_running", "message": "Model calibration cycle already in progress"}
    orch.evolution_running = True
    orch.training_phase = "loading_bars"
    orch.training_info = {
        "status": "running",
        "started_at_ms": utc_now_ms(),
        "window_bars": max(300 if research else 600, window_bars or orch.config.evolution.train_window_bars),
        "kind": "Training Ground" if research else "Daily Calibration",
        "dry_run": dry_run,
    }
    orch._set_training_progress({"stage": "loading_bars"})
    outcome = "completed"
    try:
        limit = max(300 if research else 600, window_bars or orch.config.evolution.train_window_bars)
        raw_bars_map = await orch._training_bars(limit)
        if not raw_bars_map:
            outcome = "insufficient_bars"
            return {"status": "insufficient_bars", "message": "Need at least 120 closed M1 bars per symbol"}

        config = orch.config
        tf = normalize_timeframe(config.instruments.primary_timeframe)
        tf_min = timeframe_minutes(tf)
        bars_map = (
            {
                sym: resampled
                for sym, blist in raw_bars_map.items()
                if len(resampled := resample_m1_bars(blist, tf)) >= 120
            }
            if tf != "M1"
            else raw_bars_map
        )
        if not bars_map:
            outcome = "insufficient_bars"
            return {"status": "insufficient_bars", "message": f"Need at least 120 closed {tf} bars (~{120 * tf_min} M1 bars) per symbol"}
        eff_window = max(120, limit // tf_min)
        champion_version = orch.gate.active_snapshot.version_id
        champion_trained_until_ts = orch.gate.active_snapshot.trained_until_ts
        champion_dl, champion_ml = orch.dl_net, orch.ml_labeler
        offset = orch.server_offset_sec
        orch.optimizer.backtester.server_offset_sec = offset
        orch.training_phase = "replaying"
        orch._set_training_progress({"stage": "replaying", "bars": sum(map(len, bars_map.values()))})
        _, replay_trades, (replay_x, _) = await orch._training_compute(
            orch.optimizer.backtester.run,
            bars_map,
            config,
            specs=orch.specs.copy(),
            dl_net=champion_dl if champion_dl.trained else None,
            collect_meta_samples=True,
        )
        # Bars use broker server time. The hub and live deal labels use UTC seconds.
        for trade in replay_trades:
            trade.open_time -= offset
            trade.close_time -= offset
        if not dry_run:
            await orch.experiences.record_replay(replay_trades, replay_x)

        cutoff = orch.optimizer.train_cutoff(bars_map) - offset
        samples = await orch.experiences.training_samples(
            train_cut=cutoff,
            half_life_days=config.evolution.recency_half_life_days,
            replay=(replay_trades, replay_x) if dry_run else None,
            symbols=set(config.instruments.entry_symbols) if config.instruments.entry_symbols is not None else None,
        )
        orch.training_phase = "training_and_validation"
        wfo = await orch._training_compute(
            orch.optimizer.run,
            bars_map,
            config,
            None,
            orch.specs.copy(),
            champion_dl,
            champion_ml,
            None,
            ml_samples=samples,
            report_progress=True,
            champion_trained_until_ts=champion_trained_until_ts,
        )

        orch.training_phase = "saving_results"
        orch._set_training_progress({"stage": "saving_results"})
        published_snapshot = None
        calibration_status = None
        status_message = None
        if not dry_run:
            async with orch._champion_lock:
                if orch.config.app.trading_mode == TradingMode.SIMULATOR:
                    calibration_status = "SIMULATOR_AUDIT"
                    status_message = "Simulator mode: audit only"
                elif orch.gate.active_snapshot.version_id != champion_version or orch.config is not config:
                    calibration_status = "CHAMPION_CHANGED"
                    status_message = "Active version changed during calibration"
                elif not (wfo.dl_decision.get("adopted") or wfo.ml_decision.get("adopted")):
                    calibration_status = "NO_IMPROVEMENT"
                    status_message = "Existing DL/ML models kept (OOS gate not beaten)"
                else:
                    safe_ok, safe_reason = evaluate_calibration_safety(
                        wfo.challenger_oos,
                        wfo.champion_oos,
                        champion_trained=bool(champion_dl.trained or champion_ml.trained),
                        max_dd_cap=config.evolution.oos_max_drawdown_pct,
                        min_eval_trades=timeframe_profile(tf)["min_oos_eval_trades"],
                    )
                    if not safe_ok:
                        calibration_status = "OOS_REGRESSION_BLOCKED"
                        status_message = safe_reason
                    else:
                        updated_parts = [
                            part
                            for part, adopted in (
                                ("DL", wfo.dl_decision.get("adopted")),
                                ("ML", wfo.ml_decision.get("adopted")),
                            )
                            if adopted
                        ]
                        note = f"Auto-calibrated ({' + '.join(updated_parts)})"
                        gate = deepcopy(orch.gate)
                        published_snapshot = gate.publish_calibrated_models(
                            config,
                            wfo.challenger_oos,
                            note=note,
                            current_equity=orch.account.equity,
                            trained_until_ts=cutoff + offset,
                        )
                        orch._save_version_models(champion_version, orch.dl_net, orch.ml_labeler)
                        orch._save_version_models(published_snapshot.version_id, wfo.trained_dl, wfo.trained_ml)
                        await orch.db.save_gate_state(gate.snapshots)
                        orch.gate = gate
                        orch.dl_net, orch.ml_labeler = wfo.trained_dl, wfo.trained_ml
                        orch.apply_champion_config(gate.active_config)
                        calibration_status = "CALIBRATED"
                        status_message = f"Activated {published_snapshot.version_id} ({note})"

        orch.training_info["challenger_status"] = calibration_status
        orch.training_info["message"] = status_message
        result = {
            "status": "completed",
            "challenger_status": calibration_status,
            "calibration_status": calibration_status,
            "message": status_message,
            "snapshot": published_snapshot.model_dump(mode="json") if published_snapshot else None,
            "challenger": None,
            "reflection": None,
            "dl_train": wfo.dl_train_summary,
            "ml_train": wfo.ml_train_summary,
            "dl_decision": wfo.dl_decision,
            "ml_decision": wfo.ml_decision,
            "training_bars": {symbol: len(bars) for symbol, bars in bars_map.items()},
            "train_cut_utc": cutoff,
        }
        if research or persist_audit:
            orch._set_training_progress({"stage": "building_audit"})
            audit = await orch._training_compute(
                build_training_audit,
                result=wfo,
                bars_by_symbol=bars_map,
                config=config,
                champion_dl=champion_dl,
                champion_ml=champion_ml,
                server_offset_sec=offset,
                window_bars=eff_window,
                dry_run=dry_run,
                challenger_status=calibration_status,
            )
            audit["train_cut_utc"] = cutoff
            if persist_audit:
                await orch.db.set_kv("last_research_audit", audit, utc_now_ms())
                orch.last_research_audit = audit
                if orch.config.governor.enabled:
                    by_strat = ((audit.get("oos_backtest") or {}).get("by_strategy") or [])
                    if by_strat:
                        gov_evs = orch.governor.evaluate_from_oos(
                            by_strat, audit_utc=str(audit.get("generated_utc") or "")
                        )
                        await orch._save_governor()
                        if gov_evs:
                            await orch._handle_governor_events(gov_evs)
            result["audit"] = audit
        if published_snapshot is not None:
            await orch._log_decision(
                DecisionEvent(
                    symbol="CALIBRATION",
                    category="EVOLUTION",
                    tag="MODELS CALIBRATED",
                    message=f"{published_snapshot.version_id}: {published_snapshot.note} | OOS PF={wfo.challenger_oos.profit_factor:.2f}",
                )
            )
            await orch._notify(f"Models calibrated -> {published_snapshot.version_id} ({published_snapshot.note})")
        elif calibration_status == "OOS_REGRESSION_BLOCKED" and status_message:
            await orch._log_decision(
                DecisionEvent(
                    symbol="CALIBRATION",
                    category="BLOCK",
                    tag="CALIBRATION GUARD",
                    message=status_message,
                )
            )
        return result
    except asyncio.CancelledError:
        outcome = "cancelled"
        raise
    except Exception:
        outcome = "failed"
        logging.getLogger(__name__).exception("Training/calibration failed")
        raise
    finally:
        orch.training_info.update(status=outcome, finished_at_ms=utc_now_ms())
        orch.evolution_running = False
        orch.training_phase = None


async def build_research_status(orch: TradingOrchestrator) -> dict[str, Any]:
    """Return DB M1 bar coverage, active DL/ML state, experience counts, and last OOS audit."""
    raw_cov = await orch.db.get_bar_coverage("M1")
    target_bars = max(600, orch.config.evolution.train_window_bars)
    offset = orch.server_offset_sec
    coverage = []
    seen: set[str] = set()
    for row in raw_cov:
        sym = str(row["symbol"])
        if orch.config.instruments.entry_symbols is not None and sym not in orch.config.instruments.entry_symbols:
            continue
        seen.add(sym)
        n_bars = int(row["bars"] or 0)
        min_ts = int(row["min_ts"] or 0)
        max_ts = int(row["max_ts"] or 0)
        dur = round(max(0.0, (max_ts - min_ts) / 86400.0), 2) if n_bars > 1 else 0.0
        from_utc = (
            datetime.fromtimestamp(min_ts - offset, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            if min_ts
            else "—"
        )
        to_utc = (
            datetime.fromtimestamp(max_ts - offset, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            if max_ts
            else "—"
        )
        coverage.append(
            {
                "symbol": sym,
                "bars": n_bars,
                "from_utc": from_utc,
                "to_utc": to_utc,
                "duration_days": dur,
                "pct_of_window": round(min(100.0, (n_bars / target_bars) * 100.0), 1),
            }
        )
    selected_symbols = (
        orch.config.instruments.entry_symbols
        if orch.config.instruments.entry_symbols is not None
        else orch.config.instruments.symbols
    )
    for sym in selected_symbols:
        if sym not in seen:
            coverage.append(
                {
                    "symbol": sym,
                    "bars": 0,
                    "from_utc": "—",
                    "to_utc": "—",
                    "duration_days": 0.0,
                    "pct_of_window": 0.0,
                }
            )
    audit = orch.last_research_audit
    selected = orch.config.instruments.entry_symbols
    audit_symbols = {row["symbol"] for row in audit.get("coverage", [])} if audit else set()
    scope_mismatch = bool(
        audit is not None and selected is not None and (not audit_symbols or not audit_symbols.issubset(set(selected)))
    )
    return {
        "running": orch.evolution_running or (orch._research_task is not None and not orch._research_task.done()),
        "phase": orch.training_phase,
        "training": (
            {
                **orch.training_info,
                "elapsed_seconds": round(
                    max(0, (orch.training_info.get("finished_at_ms", utc_now_ms()) - orch.training_info["started_at_ms"]) / 1000),
                    1,
                ),
            }
            if orch.training_info
            else None
        ),
        "last_job": orch._research_job,
        "experiences": await orch.experiences.get_stats(),
        "window_bars_default": target_bars,
        "recency_half_life_days": orch.config.evolution.recency_half_life_days,
        "dl_min_oos_gain": orch.config.evolution.dl_min_oos_gain,
        "ml_min_oos_gain": orch.config.evolution.ml_min_oos_gain,
        "schedule": orch.calibration_schedule_info(),
        "server_offset_sec": offset,
        "coverage": coverage,
        "dl_champion": {
            "trained": orch.dl_net.trained,
            "val_acc": round(orch.dl_net.last_val_accuracy, 4),
        },
        "ml_champion": orch.ml_labeler.diagnostics(),
        "last_audit": None if scope_mismatch else audit,
        "audit_scope_message": (
            "Previous audit used other symbols. Run a new audit for the selected market." if scope_mismatch else None
        ),
    }


async def import_csv_history(orch: TradingOrchestrator, filename: str, content: str, *, bar_buffer: int) -> dict[str, Any]:
    """Import an MT5 History Center CSV/TSV file into SQLite bars without triggering live entries."""
    parsed = await asyncio.to_thread(parse_mt5_csv_text, filename, content, orch.server_offset_sec)
    if not parsed.bars:
        raise ValueError(f"No valid M1 OHLC bars found in '{filename}' (skipped {parsed.skipped_rows} rows)")
    await orch.db.save_bars(parsed.bars)
    orch.ensure_symbol(parsed.symbol)
    recent = await orch.db.load_recent_bars(parsed.symbol, "M1", limit=bar_buffer)
    buf = orch.bars.setdefault(parsed.symbol, deque(maxlen=bar_buffer))
    buf.clear()
    buf.extend(recent)
    await orch._log_decision(
        DecisionEvent(
            symbol=parsed.symbol,
            category="EVOLUTION",
            tag="CSV IMPORT",
            message=f"Imported {len(parsed.bars):,} M1 bars for {parsed.symbol} from {filename} (skipped {parsed.skipped_rows})",
        )
    )
    return {
        "ok": True,
        "symbol": parsed.symbol,
        "imported": len(parsed.bars),
        "skipped": parsed.skipped_rows,
    }


def start_background_calibration(
    orch: TradingOrchestrator, *, window_bars: int | None, dry_run: bool
) -> dict[str, Any]:
    if orch.evolution_running or (orch._research_task is not None and not orch._research_task.done()):
        return {"status": "already_running", "message": "Model calibration cycle already in progress"}

    orch._research_job = {"status": "running", "window_bars": window_bars, "dry_run": dry_run}

    async def run() -> None:
        try:
            result = await orch.run_research_pretrain(window_bars=window_bars, dry_run=dry_run)
            orch._research_job = {
                **orch._research_job,
                **{key: result[key] for key in ("status", "message", "challenger_status") if key in result},
            }
        except Exception:
            logging.getLogger(__name__).exception("Calibration job failed")
            orch._research_job = {
                **orch._research_job,
                "status": "failed",
                "message": "Calibration failed. See the backend log for details.",
            }

    orch._research_task = asyncio.create_task(run(), name="calibration-lab")
    orch._bg_tasks.add(orch._research_task)
    orch._research_task.add_done_callback(orch._bg_tasks.discard)
    return {"status": "started"}
