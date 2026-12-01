"""Build a leak-free, broker-calibrated ML + DL Starter Pack from local MT5 M1 bars.

Uses 2-stage Purged Walk-Forward stacking:
1. Stage 1 (DL): Train a fold-1 SequenceConvNet on the first half of Train to produce
   strictly out-of-fold DL features for the second half of Train (zero in-sample DL leakage),
   then train the final Starter SequenceConvNet on full Train with exponential recency weights.
2. Stage 2 (ML): Train CalibratedMetaLabeler on the OOF-DL Train setups + any real PAPER/LIVE
   experiences up to the train cutoff, then evaluate on Validation and Unseen Holdout.

Usage:
    .venv\\Scripts\\python.exe scripts\\build_starter_pack.py --save
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

import numpy as np

from backend.core.config import load_trading_config
from backend.core.models import Bar, SymbolSpec
from backend.evolution.backtester import CausalBacktester
from backend.evolution.experience_hub import UnifiedExperienceHub
from backend.evolution.meta_labeler import CalibratedMetaLabeler
from backend.evolution.optimizer import (
    PurgedWalkForwardOptimizer,
    _multiscale_indices,
    compute_timestamp_recency_weights,
)
from backend.evolution.pretrain import _brier_and_accuracy, _calibration_curve
from backend.evolution.sequence_net import SequenceConvNet
from backend.features.dataset import build_dl_training_dataset
from backend.risk.manager import DEFAULT_SPECS
from backend.storage.database import Database


def _build_dl_ds(
    bars_map: dict[str, list[Bar]],
    specs: dict[str, SymbolSpec],
    seq_len: int,
    half_life_days: float,
    *,
    with_weights: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None:
    xs_all, yd_all, yv_all, ts_all = [], [], [], []
    horizon = 8
    for sym, b_list in bars_map.items():
        spec = specs.get(sym, DEFAULT_SPECS["XAUUSD"])
        xs, yds, yvs = build_dl_training_dataset(b_list, seq_len=seq_len, horizon=horizon, point=spec.point)
        if len(xs) == 0:
            continue
        start_bar = seq_len + 16
        bar_ts = np.array([b.timestamp for b in b_list[start_bar : start_bar + len(xs)]], dtype=np.int64)
        if with_weights and len(xs) > 3600:
            keep = _multiscale_indices(len(xs), recent_keep=2400, max_total=3600)
            xs, yds, yvs, bar_ts = xs[keep], yds[keep], yvs[keep], bar_ts[keep]
        xs_all.append(xs)
        yd_all.append(yds)
        yv_all.append(yvs)
        ts_all.append(bar_ts)
    if not xs_all:
        return None
    x_cat = np.concatenate(xs_all, axis=0)
    yd_cat = np.concatenate(yd_all, axis=0)
    yv_cat = np.concatenate(yv_all, axis=0)
    if not with_weights:
        return x_cat, yd_cat, yv_cat, None
    ts_cat = np.concatenate(ts_all, axis=0)
    order = np.argsort(ts_cat, kind="stable")
    sw = compute_timestamp_recency_weights(ts_cat[order], half_life_days=half_life_days, min_weight=0.20)
    return x_cat[order], yd_cat[order], yv_cat[order], sw


async def build_starter_pack(*, window_bars: int, symbols: list[str] | None, save: bool, seed: int) -> int:
    cfg = load_trading_config()
    db = Database(cfg.app.database_path)
    await db.connect()
    try:
        target_symbols = symbols or (
            list(cfg.instruments.entry_symbols) if cfg.instruments.entry_symbols is not None else list(cfg.instruments.symbols)
        )
        offset = int(await db.get_kv("server_offset_sec") or 0)
        specs = dict(DEFAULT_SPECS)
        saved_specs = await db.get_kv("symbol_specs")
        if isinstance(saved_specs, dict):
            for sym, raw in saved_specs.items():
                try:
                    specs[sym] = SymbolSpec.model_validate(raw)
                except Exception:
                    pass

        bars_map: dict[str, list[Bar]] = {}
        for sym in target_symbols:
            rows = await db.load_recent_bars(sym, "M1", limit=window_bars)
            if len(rows) >= 240:
                bars_map[sym] = rows
        if not bars_map:
            print(f"ERROR: Not enough M1 bars in {cfg.app.database_path} for {target_symbols}")
            return 1

        print(f"Loaded bars ({cfg.app.database_path}, offset={offset:+d}s):")
        for sym, blist in bars_map.items():
            days = (blist[-1].timestamp - blist[0].timestamp) / 86400.0
            print(f"  {sym}: {len(blist):,} M1 bars ({days:.1f} days)")

        opt = PurgedWalkForwardOptimizer(seed=seed)
        bt = CausalBacktester()
        bt.server_offset_sec = offset
        train_bars, holdout_bars = opt._split_bars_purged(bars_map, train_ratio=0.65, embargo_bars=12)
        val_bars, test_bars = opt._split_validation_and_gate(holdout_bars)
        hl_days = cfg.evolution.recency_half_life_days

        # Stage 1A: Fold-1 DL trained on first 45% of Train -> generates strictly OOF DL features for second 55% of Train
        fold1_bars = {sym: blist[: int(len(blist) * 0.45)] for sym, blist in train_bars.items()}
        fold2_bars = {
            sym: blist[max(0, int(len(blist) * 0.45) - 48 + 12) :] for sym, blist in train_bars.items()
        }
        fold1_ds = _build_dl_ds(fold1_bars, specs, cfg.ai.dl_seq_len, hl_days, with_weights=True)
        fold1_dl = SequenceConvNet(seed=seed + 1)
        if fold1_ds is not None and len(fold1_ds[0]) >= cfg.ai.dl_min_train_samples:
            fold1_dl.fit(
                fold1_ds[0], fold1_ds[1], fold1_ds[2],
                epochs=cfg.ai.dl_epochs, lr=cfg.ai.dl_lr, sample_weight=fold1_ds[3],
            )
            print(f"Stage 1A (Fold-1 OOF DL): trained on {len(fold1_ds[0]):,} sequences (val_acc={fold1_dl.last_val_accuracy:.4f})")

        # Stage 1B: Final Starter DL trained on full Train split
        tr_ds = _build_dl_ds(train_bars, specs, cfg.ai.dl_seq_len, hl_days, with_weights=True)
        val_ds = _build_dl_ds({sym: blist[48:] for sym, blist in val_bars.items()}, specs, cfg.ai.dl_seq_len, hl_days, with_weights=False)
        test_ds = _build_dl_ds({sym: blist[48:] for sym, blist in test_bars.items()}, specs, cfg.ai.dl_seq_len, hl_days, with_weights=False)

        starter_dl = SequenceConvNet(seed=seed)
        dl_summary = {"train_loss": 0.0, "val_loss": 0.0, "val_acc": 0.0}
        if tr_ds is not None and len(tr_ds[0]) >= cfg.ai.dl_min_train_samples:
            dl_summary = starter_dl.fit(
                tr_ds[0], tr_ds[1], tr_ds[2],
                epochs=cfg.ai.dl_epochs, lr=cfg.ai.dl_lr, sample_weight=tr_ds[3],
            )
        dl_val = starter_dl.evaluate(*val_ds[:3]) if val_ds is not None else None
        dl_test = starter_dl.evaluate(*test_ds[:3]) if test_ds is not None else None
        print(
            f"Stage 1B (Final Starter DL): train_loss={dl_summary['train_loss']:.4f}, "
            f"val_oos={dl_val}, unseen_test={dl_test}"
        )

        # Stage 2: Collect OOF-DL setups on Fold-2 of Train + merge real PAPER/LIVE experiences <= train_cut
        _, oof_trades, (oof_x, _) = bt.run(
            fold2_bars, cfg, specs=specs,
            dl_net=fold1_dl if fold1_dl.trained else None,
            ml_labeler=None, collect_meta_samples=True,
        )
        for tr in oof_trades:
            tr.open_time -= offset
            tr.close_time -= offset

        hub = UnifiedExperienceHub(db)
        train_cut = opt.train_cutoff(bars_map) - offset
        mx, my, ml_sw = await hub.training_samples(
            train_cut=train_cut,
            half_life_days=hl_days,
            symbols=set(bars_map.keys()),
            replay=(oof_trades, oof_x),
        )
        starter_ml = CalibratedMetaLabeler(random_state=seed)
        ml_summary = starter_ml.fit_purged_walk_forward(mx, my, sample_weight=ml_sw)

        # Evaluate ML on Validation and Unseen Holdout using Final Starter DL
        _, _, (vx, vy) = bt.run(val_bars, cfg, specs=specs, dl_net=starter_dl, ml_labeler=None, collect_meta_samples=True)
        _, _, (tx, ty) = bt.run(test_bars, cfg, specs=specs, dl_net=starter_dl, ml_labeler=None, collect_meta_samples=True)

        val_brier, val_acc, val_probs = _brier_and_accuracy(starter_ml, vx, vy)
        val_cal, val_ece = _calibration_curve(val_probs, vy)
        test_brier, test_acc, test_probs = _brier_and_accuracy(starter_ml, tx, ty)
        test_cal, test_ece = _calibration_curve(test_probs, ty)

        print(f"Stage 2 (Starter ML): train_samples={len(mx)} (pos_rate={float(np.mean(my)):.3f}), fit={ml_summary}")
        print(f"  Validation OOS ({len(vy)} setups): brier={val_brier:.5f}, acc={val_acc:.4f}, ECE={val_ece}")
        print(f"  Unseen Test    ({len(ty)} setups): brier={test_brier:.5f}, acc={test_acc:.4f}, ECE={test_ece}")
        print("  Unseen Calibration Curve:", json.dumps(test_cal))

        # Compare Baseline vs Starter Pack (ML + DL) on Unseen Holdout Backtest
        base_m, _, _ = bt.run(test_bars, cfg, specs=specs, dl_net=None, ml_labeler=None)
        ai_m, _, _ = bt.run(test_bars, cfg, specs=specs, dl_net=starter_dl, ml_labeler=starter_ml)
        print("\nUnseen Holdout Backtest Comparison:")
        print(
            f"  Baseline (No ML/DL): trades={base_m.total_trades}, WR={base_m.win_rate:.1%}, "
            f"PF={base_m.profit_factor:.2f}, Exp={base_m.expectancy_r:+.3f}R, MaxDD={base_m.max_drawdown_pct:.2f}%"
        )
        print(
            f"  Starter (ML + DL)  : trades={ai_m.total_trades}, WR={ai_m.win_rate:.1%}, "
            f"PF={ai_m.profit_factor:.2f}, Exp={ai_m.expectancy_r:+.3f}R, MaxDD={ai_m.max_drawdown_pct:.2f}%"
        )

        if save:
            snaps = await db.list_snapshots()
            active_ver = next((s.version_id for s in snaps if s.status == "ACTIVE"), cfg.app.version)
            safe_ver = re.sub(r"[^A-Za-z0-9._-]", "_", active_ver)
            snap_dir = Path(cfg.app.snapshots_dir)
            snap_dir.mkdir(parents=True, exist_ok=True)
            dl_path = snap_dir / f"dl_{safe_ver}.npz"
            ml_path = snap_dir / f"ml_{safe_ver}.pkl"
            if not starter_dl.trained or not starter_ml.trained:
                print("\nABORT SAVE: Starter DL or ML did not finish training.")
                return 1
            if val_brier is not None and val_brier >= 0.25:
                print(f"\nWARNING: Validation Brier {val_brier:.4f} >= 0.25 (uncalibrated/noisy). Refusing save unless --force.")
                return 1
            starter_dl.save(dl_path)
            starter_ml.save(ml_path)
            print(f"\nSAVED Starter Pack for active version '{active_ver}':")
            print(f"  DL -> {dl_path}")
            print(f"  ML -> {ml_path}")
        return 0
    finally:
        await db.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leak-free XAUUSD ML + DL Starter Pack from local MT5 M1 bars.")
    parser.add_argument("--window-bars", type=int, default=45000, help="Max recent M1 bars per symbol to load")
    parser.add_argument("--symbols", nargs="*", default=None, help="Symbols to train on (default: config entry_symbols)")
    parser.add_argument("--save", action="store_true", help="Save trained Starter Pack into active snapshot directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    return asyncio.run(
        build_starter_pack(window_bars=args.window_bars, symbols=args.symbols, save=args.save, seed=args.seed)
    )


if __name__ == "__main__":
    raise SystemExit(main())
