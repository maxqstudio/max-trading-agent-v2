from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Callable, Any

import numpy as np
from sklearn.metrics import brier_score_loss

from backend.core.config import TradingConfig, get_nested_value
from backend.core.models import BacktestMetrics, Bar, ParameterPatch, SymbolSpec, TradeRecord
from backend.core.security import apply_safe_patches
from backend.evolution.backtester import CausalBacktester
from backend.evolution.meta_labeler import CalibratedMetaLabeler
from backend.evolution.monte_carlo import run_monte_carlo_stress
from backend.evolution.sequence_net import SequenceConvNet
from backend.features.dataset import build_dl_training_dataset
from backend.features.timeframe import infer_bar_minutes, timeframe_profile
from backend.risk.manager import DEFAULT_SPECS

TUNABLE_SPACE: dict[str, tuple[float, float]] = {
    "risk.max_spread_atr_ratio": (0.18, 0.38),
    "ai.ml_min_probability": (0.46, 0.64),
    "ai.rl_exit_be_trigger_r": (0.65, 1.15),
    "ai.rl_exit_trail_trigger_r": (1.00, 1.70),
    "strategies.liquidity_sweep.min_wick_ratio": (0.48, 0.70),
    "strategies.liquidity_sweep.sl_atr_mult": (1.15, 1.95),
    "strategies.liquidity_sweep.tp_atr_mult": (1.80, 3.00),
    "strategies.micro_breakout.min_body_atr": (0.35, 0.75),
    "strategies.micro_breakout.sl_atr_mult": (1.10, 1.90),
    "strategies.micro_breakout.tp_atr_mult": (1.90, 3.20),
    "strategies.ema_vwap_pullback.min_adx": (16.0, 26.0),
    "strategies.structure_shift.min_engulf_body_atr": (0.35, 0.80),
    "strategies.structure_shift.sl_buffer_atr": (0.10, 0.50),
    "strategies.day_range_reversal.tp_rr": (1.2, 2.5),
    "strategies.band_reversion.sl_buffer_atr": (0.15, 0.60),
}


@dataclass(slots=True)
class WFOResult:
    best_config: TradingConfig
    best_patches: list[ParameterPatch]
    champion_oos: BacktestMetrics
    challenger_oos: BacktestMetrics
    dl_train_summary: dict[str, float]
    ml_train_summary: dict[str, float]
    trained_dl: SequenceConvNet
    trained_ml: CalibratedMetaLabeler
    # What happened to each model this cycle: kept the champion or adopted the new one, and why.
    dl_decision: dict = field(default_factory=dict)
    ml_decision: dict = field(default_factory=dict)
    candidate_dl: SequenceConvNet | None = None
    candidate_ml: CalibratedMetaLabeler | None = None
    oos_dl_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    oos_ml_data: tuple[np.ndarray, np.ndarray] | None = None
    oos_trades: list[TradeRecord] = field(default_factory=list)
    train_ml_brier: float | None = None


def compute_timestamp_recency_weights(
    timestamps: list[int] | np.ndarray,
    half_life_days: float = 5.0,
    min_weight: float = 0.20,
) -> np.ndarray:
    """Exponential time-decay weights from real Unix timestamps (mean-normalized to 1.0).

    Recent bars/trades receive weight ~1.0 while older regimes decay gently toward ``min_weight``
    so the models adapt to current volatility without forgetting older market regimes.
    """
    ts = np.asarray(timestamps, dtype=np.float64)
    if len(ts) == 0:
        return np.empty((0,), dtype=np.float64)
    max_ts = float(np.max(ts))
    age_days = np.maximum(0.0, (max_ts - ts) / 86400.0)
    hl = max(float(half_life_days), 0.25)
    raw = np.clip(np.power(0.5, age_days / hl), min_weight, 1.0)
    mean_w = float(np.mean(raw))
    return raw / mean_w if mean_w > 1e-12 else np.ones_like(raw)


def _multiscale_indices(n: int, recent_keep: int = 2400, max_total: int = 3600) -> np.ndarray:
    """Keep 100% of recent bars and evenly strided older history so 14-day CPU training stays fast."""
    if n <= max_total:
        return np.arange(n, dtype=np.int64)
    recent_start = max(0, n - recent_keep)
    older_budget = max(200, max_total - (n - recent_start))
    older_idx = np.linspace(0, max(0, recent_start - 1), older_budget, dtype=np.int64)
    older_idx = np.unique(older_idx)
    recent_idx = np.arange(recent_start, n, dtype=np.int64)
    return np.concatenate([older_idx, recent_idx])


class PurgedWalkForwardOptimizer:
    """Purged & Embargoed Walk-Forward Retrainer for DL 1D-CNN, ML Meta-Labeler, and Strategy Params."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.backtester = CausalBacktester()

    @staticmethod
    def _bar_step_sec(bars_by_symbol: dict[str, list[Bar]]) -> int:
        for bars in bars_by_symbol.values():
            if len(bars) >= 2:
                return infer_bar_minutes(bars) * 60
        return 60

    def train_cutoff(self, bars_by_symbol: dict[str, list[Bar]], train_ratio: float = 0.65) -> int:
        bar_sec = self._bar_step_sec(bars_by_symbol)
        return min(bars[int(len(bars) * train_ratio) - 1].timestamp + bar_sec
                   for bars in bars_by_symbol.values() if len(bars) >= 120)

    def _split_bars_purged(
        self,
        bars_by_symbol: dict[str, list[Bar]],
        train_ratio: float = 0.65,
        embargo_bars: int = 12,
    ) -> tuple[dict[str, list[Bar]], dict[str, list[Bar]]]:
        train_map: dict[str, list[Bar]] = {}
        oos_map: dict[str, list[Bar]] = {}
        bar_sec = self._bar_step_sec(bars_by_symbol)
        cutoff = self.train_cutoff(bars_by_symbol, train_ratio)
        for sym, bars in bars_by_symbol.items():
            if len(bars) < 120:
                continue
            end_train = bisect_right(bars, cutoff - bar_sec, key=lambda bar: bar.timestamp)
            start_oos = bisect_right(bars, cutoff, key=lambda bar: bar.timestamp) + embargo_bars
            train_map[sym] = bars[:end_train]
            if start_oos + 2 < len(bars):
                # Backtester starts scanning at index 48. The prefix is indicator context.
                oos_map[sym] = bars[start_oos - 48:] if start_oos >= 48 else bars
        return train_map, oos_map

    def _split_validation_and_gate(
        self, oos_bars: dict[str, list[Bar]],
    ) -> tuple[dict[str, list[Bar]], dict[str, list[Bar]]]:
        if not oos_bars:
            return {}, {}
        bar_sec = self._bar_step_sec(oos_bars)
        boundary = min(bars[(48 + len(bars)) // 2].timestamp for bars in oos_bars.values())
        validation, gate = {}, {}
        for sym, bars in oos_bars.items():
            end = bisect_right(bars, boundary - bar_sec, key=lambda bar: bar.timestamp)
            start = bisect_right(bars, boundary, key=lambda bar: bar.timestamp)
            if end > 50:
                validation[sym] = bars[:end]
            if start + 2 < len(bars):
                gate[sym] = bars[max(0, start - 48):]
        return validation, gate

    def _unseen_validation_slice(
        self,
        validation_bars: dict[str, list[Bar]],
        champion_trained_until_ts: int,
    ) -> tuple[dict[str, list[Bar]], bool]:
        """Slice validation bars strictly after the Champion's previous train cutoff to avoid overlap bias."""
        if champion_trained_until_ts <= 0:
            return validation_bars, False
        bar_min = infer_bar_minutes(next(iter(validation_bars.values()), []))
        tf_name = "M15" if bar_min >= 15 else ("M5" if bar_min >= 5 else "M1")
        min_unseen = timeframe_profile(tf_name)["min_unseen_val_bars"]
        sliced: dict[str, list[Bar]] = {}
        for sym, bars in validation_bars.items():
            idx = bisect_right(bars, champion_trained_until_ts, key=lambda bar: bar.timestamp)
            unseen_count = len(bars) - idx
            if unseen_count >= min_unseen:
                # Keep 48-bar indicator context prefix before the first strictly unseen bar.
                sliced[sym] = bars[max(0, idx - 48):]
        if sliced:
            return sliced, True
        return validation_bars, False

    def run(
        self,
        bars_by_symbol: dict[str, list[Bar]],
        champion_config: TradingConfig,
        extra_patches: list[ParameterPatch] | None = None,
        specs: dict[str, SymbolSpec] | None = None,
        champion_dl: SequenceConvNet | None = None,
        champion_ml: CalibratedMetaLabeler | None = None,
        param_window_bars: int | None = None,
        *,
        ml_samples: tuple[np.ndarray, np.ndarray, np.ndarray],
        progress: Callable[[dict[str, Any]], None] | None = None,
        champion_trained_until_ts: int = 0,
    ) -> WFOResult:
        def report(stage, **details):
            if progress:
                progress({"stage": stage, **details})

        report("building_dl_dataset")
        sym_specs = specs or DEFAULT_SPECS
        train_bars, holdout_bars = self._split_bars_purged(bars_by_symbol)
        validation_bars, oos_bars = self._split_validation_and_gate(holdout_bars)
        cmp_validation_bars, strict_unseen = self._unseen_validation_slice(validation_bars, champion_trained_until_ts)

        # 1. Train the DL 1D-CNN on historical bars with exponential recency weights.
        hl_days = champion_config.evolution.recency_half_life_days

        def dl_dataset(
            bmap: dict[str, list[Bar]], *, with_weights: bool = False
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None:
            xs_all, yd_all, yv_all, ts_all = [], [], [], []
            seq_len = champion_config.ai.dl_seq_len
            horizon = 8
            for sym, b_list in bmap.items():
                spec = sym_specs.get(sym, DEFAULT_SPECS["XAUUSD"])
                xs, yds, yvs = build_dl_training_dataset(b_list, seq_len=seq_len, horizon=horizon, point=spec.point)
                if len(xs) == 0:
                    continue
                # Timestamps aligned with build_dl_training_dataset's end_idx = range(seq_len+16, len(bars)-horizon)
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
            # Sort globally by timestamp so chronological train/val split inside fit() never leaks across symbols!
            ts_cat = np.concatenate(ts_all, axis=0)
            order = np.argsort(ts_cat, kind="stable")
            sw = compute_timestamp_recency_weights(ts_cat[order], half_life_days=hl_days)
            return x_cat[order], yd_cat[order], yv_cat[order], sw

        # A deployed model may already have seen bars inside this run's holdout.
        warm = False
        new_dl = SequenceConvNet(seed=int(self.rng.integers(1, 10000)))
        dl_summary = {"train_loss": 0.0, "val_loss": 0.0, "val_acc": 0.0}
        tr_ds = dl_dataset(train_bars, with_weights=True)
        oos_ds_full = dl_dataset({sym: bars[48:] for sym, bars in cmp_validation_bars.items()}, with_weights=False)
        oos_ds = oos_ds_full[:3] if oos_ds_full is not None else None
        if tr_ds is not None and len(tr_ds[0]) >= champion_config.ai.dl_min_train_samples:
            dl_summary = new_dl.fit(
                tr_ds[0], tr_ds[1], tr_ds[2], epochs=champion_config.ai.dl_epochs,
                lr=champion_config.ai.dl_lr, sample_weight=tr_ds[3], progress=progress,
            )
        report("validating_dl")
        dl_net, dl_decision = _pick_dl(
            champion_dl, new_dl, oos_ds, warm, min_oos_gain=champion_config.evolution.dl_min_oos_gain
        )
        dl_decision["strict_unseen_validation"] = strict_unseen

        # 2. ML Meta-Labeler: trained on multi-day setups sorted chronologically with exponential
        #    time-decay weights, adopted only if OOS Brier beats champion by ``ml_min_oos_gain``.
        prof = timeframe_profile(champion_config.instruments.primary_timeframe)
        mx, my, ml_sw = ml_samples
        new_ml = CalibratedMetaLabeler()
        report("training_ml", samples=len(mx))
        ml_summary = new_ml.fit_purged_walk_forward(
            mx, my, sample_weight=ml_sw, min_samples=prof["min_train_setups"]
        )
        ml_summary["eligible_samples"] = len(mx)
        report("validating_ml")
        _, _, (ox, oy) = self.backtester.run(
            cmp_validation_bars,
            champion_config,
            specs=sym_specs,
            dl_net=dl_net if dl_net.trained else None,
            ml_labeler=None,
            collect_meta_samples=True,
        )
        ml_labeler, ml_decision = _pick_ml(
            champion_ml, new_ml, ox, oy,
            min_oos_gain=champion_config.evolution.ml_min_oos_gain,
            min_oos_setups=prof["min_oos_setups"],
        )
        ml_decision["strict_unseen_validation"] = strict_unseen

        # 3. Evaluate Champion baseline vs newly calibrated models on Unseen Out-of-Sample split + Monte Carlo.
        #    Strategy parameters are kept frozen during daily model calibration to prevent parameter overfitting.
        del extra_patches, param_window_bars
        report("champion_oos")
        champ_oos, champ_trades, _ = self.backtester.run(
            oos_bars,
            champion_config,
            specs=sym_specs,
            dl_net=champion_dl,
            ml_labeler=champion_ml,
        )
        mc_c = run_monte_carlo_stress(
            [t.pnl_r for t in champ_trades],
            risk_per_trade_pct=champion_config.risk.risk_per_trade_pct,
            iterations=champion_config.evolution.monte_carlo_iterations,
        )
        champ_oos.mc_p95_dd_pct = mc_c.p95_max_dd_pct
        champ_oos.mc_ruin_prob = mc_c.ruin_probability

        best_cfg = champion_config
        best_patches: list[ParameterPatch] = []

        report("candidate_oos")
        best_oos, oos_trades, _ = self.backtester.run(
            oos_bars, best_cfg, specs=sym_specs, dl_net=dl_net, ml_labeler=ml_labeler,
        )
        report("monte_carlo", iterations=best_cfg.evolution.monte_carlo_iterations)
        mc = run_monte_carlo_stress(
            [trade.pnl_r for trade in oos_trades],
            risk_per_trade_pct=best_cfg.risk.risk_per_trade_pct,
            iterations=best_cfg.evolution.monte_carlo_iterations,
        )
        best_oos.mc_p95_dd_pct = mc.p95_max_dd_pct
        best_oos.mc_ruin_prob = mc.ruin_probability

        return WFOResult(
            best_config=best_cfg,
            best_patches=best_patches,
            champion_oos=champ_oos,
            challenger_oos=best_oos,
            dl_train_summary=dl_summary,
            ml_train_summary=ml_summary,
            trained_dl=dl_net,
            trained_ml=ml_labeler,
            dl_decision=dl_decision,
            ml_decision=ml_decision,
            candidate_dl=new_dl,
            candidate_ml=new_ml,
            oos_dl_data=oos_ds,
            oos_ml_data=(ox, oy),
            oos_trades=oos_trades,
            train_ml_brier=float(brier_score_loss(my, new_ml.predict_proba_batch(mx))) if new_ml.trained else None,
        )


def _pick_dl(
    champion: SequenceConvNet | None,
    new: SequenceConvNet,
    oos: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    warm: bool,
    *,
    min_oos_gain: float = 0.005,
) -> tuple[SequenceConvNet, dict]:
    has_champ = champion is not None and champion.trained
    if not new.trained:
        return (champion if has_champ else new), {"adopted": False, "reason": "training skipped (too little data)", "warm_start": warm}
    if not has_champ:
        return new, {"adopted": True, "reason": "first model", "warm_start": False}
    c = champion.evaluate(*oos) if oos is not None else None
    n = new.evaluate(*oos) if oos is not None else None
    if c is None or n is None:
        return champion, {"adopted": False, "reason": "no out-of-sample data to compare", "warm_start": warm}
    gain = round(c["loss"] - n["loss"], 5)
    better = gain >= min_oos_gain
    return (new if better else champion), {
        "adopted": better,
        "reason": f"OOS loss {n['loss']:.4f} vs champion {c['loss']:.4f} (gain {gain:+.4f}, min {min_oos_gain:.4f})",
        "warm_start": warm,
        "new": n,
        "champion": c,
    }


def _score_ml_model(model: Any, ox: np.ndarray, oy: np.ndarray, min_oos_setups: int) -> float | None:
    if isinstance(model, CalibratedMetaLabeler):
        return model.score(ox, oy, min_samples=min_oos_setups)
    return model.score(ox, oy)


def _pick_ml(
    champion: CalibratedMetaLabeler | None,
    new: CalibratedMetaLabeler,
    ox: np.ndarray,
    oy: np.ndarray,
    *,
    min_oos_gain: float = 0.005,
    min_oos_setups: int = 10,
) -> tuple[CalibratedMetaLabeler, dict]:
    has_champ = champion is not None and champion.trained
    if not new.trained:
        return (champion if has_champ else new), {"adopted": False, "reason": "training skipped (too few setups)"}
    if not has_champ:
        n = _score_ml_model(new, ox, oy, min_oos_setups)
        if n is not None and n >= 0.25:
            return (champion if champion is not None else CalibratedMetaLabeler()), {
                "adopted": False,
                "reason": f"first model rejected (OOS Brier {n:.4f} >= 0.2500)",
            }
        return new, {"adopted": True, "reason": f"first model (OOS Brier {n:.4f})" if n is not None else "first model"}
    c, n = _score_ml_model(champion, ox, oy, min_oos_setups), _score_ml_model(new, ox, oy, min_oos_setups)
    if c is None or n is None:
        return champion, {
            "adopted": False,
            "reason": f"insufficient out-of-sample setups ({len(oy)}) to safely compare against active model",
        }
    gain = round(c - n, 5)
    better = gain >= min_oos_gain
    return (new if better else champion), {
        "adopted": better,
        "reason": f"OOS Brier {n:.4f} vs champion {c:.4f} (gain {gain:+.4f}, min {min_oos_gain:.4f})",
        "new_brier": n,
        "champion_brier": c,
        "oos_setups": int(len(oy)),
    }


def evaluate_calibration_safety(
    challenger_oos: BacktestMetrics,
    champion_oos: BacktestMetrics,
    *,
    champion_trained: bool,
    max_dd_cap: float = 3.0,
    min_eval_trades: int = 10,
) -> tuple[bool, str]:
    """Unseen OOS non-regression + Monte Carlo ruin guard before auto-activating calibrated models."""
    if challenger_oos.mc_ruin_prob > 0.05:
        return False, f"Blocked by OOS Monte Carlo ruin risk ({challenger_oos.mc_ruin_prob:.1%} > 5.0%)"
    if challenger_oos.total_trades >= min_eval_trades and champion_oos.total_trades >= min_eval_trades:
        if challenger_oos.profit_factor < champion_oos.profit_factor - 0.05:
            return (
                False,
                f"Blocked by OOS PF regression ({challenger_oos.profit_factor:.2f} < active {champion_oos.profit_factor:.2f} - 0.05)",
            )
        if champion_trained and challenger_oos.max_drawdown_pct > max(champion_oos.max_drawdown_pct + 2.0, max_dd_cap):
            return (
                False,
                f"Blocked by OOS Max DD regression ({challenger_oos.max_drawdown_pct:.2f}% > active {champion_oos.max_drawdown_pct:.2f}%)",
            )
    return True, "Passed Unseen OOS non-regression & Monte Carlo ruin check"
