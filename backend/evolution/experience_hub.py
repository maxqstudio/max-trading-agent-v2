"""Store labeled experiences with source provenance and enforce chronological training cutoffs."""

from __future__ import annotations

import json
from typing import Any, Sequence

import numpy as np

from backend.core.models import TradeRecord, utc_now_ms
from backend.features.dataset import META_FEATURE_NAMES
from backend.evolution.optimizer import compute_timestamp_recency_weights
from backend.storage.database import Database

SOURCE_WEIGHTS: dict[str, float] = {
    "LIVE": 1.00,
    "PAPER": 0.85,
    "SHADOW": 0.85,
    "BACKTEST": 0.30,
}

ALL_SOURCES: tuple[str, ...] = ("LIVE", "PAPER", "SHADOW", "BACKTEST")


class UnifiedExperienceHub:
    """Single-door ingestion and weighted training-sample provider across all 4 data sources."""

    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def weight_for(source: str) -> float:
        return SOURCE_WEIGHTS[source.upper()]

    def _to_row(
        self,
        trade: TradeRecord,
        *,
        source: str,
        book: str,
        features: Sequence[float] | np.ndarray | None = None,
        exp_id: str | None = None,
    ) -> tuple[Any, ...]:
        src = source.upper()
        w = self.weight_for(src)
        feat_list = []
        if features is not None:
            vector = np.asarray(features, dtype=np.float64)
            if vector.shape == (len(META_FEATURE_NAMES),) and np.isfinite(vector).all():
                feat_list = vector.tolist()
        eid = exp_id or f"{src.lower()}-{book}-{trade.trade_id}"
        return (
            eid,
            src,
            book,
            trade.symbol,
            trade.strategy_id,
            trade.regime.value,
            trade.side.value,
            int(trade.open_time),
            int(trade.close_time),
            float(trade.pnl_r),
            float(trade.pnl_money),
            float(trade.mae_r),
            float(trade.mfe_r),
            float(trade.spread_at_entry),
            float(trade.ml_confidence),
            float(trade.dl_confidence),
            str(trade.exit_reason),
            json.dumps(feat_list, separators=(",", ":")),
            1 if trade.pnl_r > 0 else 0,
            float(w),
            utc_now_ms(),
        )

    async def record(
        self,
        trade: TradeRecord,
        *,
        source: str,
        book: str,
        features: Sequence[float] | np.ndarray | None = None,
        journal: bool = False,
    ) -> None:
        """Record a single closed experience from LIVE, PAPER, SHADOW, or BACKTEST."""
        row = self._to_row(trade, source=source, book=book, features=features)
        if journal:
            await self.db.save_trade(trade, experience=row)
        else:
            await self.db.save_experience(row)

    async def record_replay(
        self,
        trades: Sequence[TradeRecord],
        features: np.ndarray,
    ) -> None:
        if len(trades) != len(features):
            raise ValueError("Replay trades and features must align")
        rows = [
            self._to_row(
                trade, source="BACKTEST", book="training_ground", features=vector,
                exp_id=f"bt:{trade.symbol}:{trade.strategy_id}:{trade.side.value}:{trade.open_time}",
            )
            for trade, vector in zip(trades, features, strict=True)
        ]
        await self.db.replace_backtest_experiences(rows)

    async def get_stats(self) -> dict[str, Any]:
        """Per-source experience counts, win rates, avg R, and configured trust weights."""
        raw = await self.db.get_experience_stats()
        by_src = {str(r["source"]): r for r in raw}
        sources_out: list[dict[str, Any]] = []
        total_all = 0
        total_features = 0
        for src in ALL_SOURCES:
            r = by_src.get(src)
            cnt = int(r["total"]) if r else 0
            w_feat = int(r["with_features"] or 0) if r else 0
            wins = int(r["wins"] or 0) if r else 0
            avg_r = round(float(r["avg_r"]), 3) if (r and r["avg_r"] is not None) else 0.0
            total_all += cnt
            total_features += w_feat
            sources_out.append(
                {
                    "source": src,
                    "weight": self.weight_for(src),
                    "total": cnt,
                    "with_features": w_feat,
                    "win_rate": round(wins / cnt, 4) if cnt > 0 else 0.0,
                    "avg_r": avg_r,
                }
            )
        return {
            "total": total_all,
            "with_features": total_features,
            "sources": sources_out,
        }

    async def training_samples(
        self,
        *,
        train_cut: int,
        half_life_days: float = 5.0,
        limit: int = 4000,
        symbols: set[str] | None = None,
        replay: tuple[Sequence[TradeRecord], np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return chronological features, labels, and weights for outcomes known by train_cut."""
        samples: list[tuple[int, np.ndarray, int, float]] = []
        feature_count = len(META_FEATURE_NAMES)
        for source in ALL_SOURCES:
            if replay is not None and source == "BACKTEST":
                continue
            rows = await self.db.list_experiences(
                sources=[source], with_features_only=True, train_cut=train_cut, limit=limit,
            )
            for row in rows:
                if symbols is not None and row["symbol"] not in symbols:
                    continue
                try:
                    vector = np.asarray(json.loads(row["features_json"]), dtype=np.float64)
                except (TypeError, ValueError):
                    continue
                if vector.shape == (feature_count,) and np.isfinite(vector).all():
                    samples.append((row["open_time"], vector, row["label"], row["source_weight"]))
        if replay is not None:
            trades, features = replay
            replay_samples = [
                (trade.open_time, vector, int(trade.pnl_r > 0), self.weight_for("BACKTEST"))
                for trade, vector in zip(trades, features, strict=True)
                if (symbols is None or trade.symbol in symbols)
                and trade.open_time <= trade.close_time <= train_cut
                and vector.shape == (feature_count,) and np.isfinite(vector).all()
            ]
            samples.extend(sorted(replay_samples, key=lambda sample: sample[0])[-limit:])
        if not samples:
            return np.empty((0, feature_count)), np.empty(0, dtype=np.int64), np.empty(0)
        samples.sort(key=lambda sample: sample[0])
        timestamps, vectors, labels, source_weights = zip(*samples)
        decay = compute_timestamp_recency_weights(timestamps, half_life_days=half_life_days, min_weight=0.20)
        return np.stack(vectors), np.asarray(labels, dtype=np.int64), np.asarray(source_weights) * decay
