"""Resample whole market days/sessions, retaining related symbol outcomes together."""
from collections import defaultdict
import math

import numpy as np

from backend.features.htf import session_of


def block_bootstrap_stress(trades, *, initial_equity, iterations=1000, seed=42,
                           block="day", cost_multiplier=1., block_length=1):
    if (not math.isfinite(initial_equity) or initial_equity <= 0 or iterations <= 0
            or block not in ("day", "session") or block_length < 1
            or not math.isfinite(cost_multiplier) or cost_multiplier < 1):
        raise ValueError("Invalid block bootstrap assumptions")
    grouped = defaultdict(list)
    for trade in sorted(trades, key=lambda t: (t["time_ms"], t["symbol"])):
        if not all(math.isfinite(trade[k]) for k in ("time_ms", "net_money", "transaction_costs")) or trade["transaction_costs"] < 0:
            raise ValueError("Invalid portfolio trade evidence")
        seconds = trade["time_ms"] // 1000
        key = (seconds // 86400, session_of(seconds) if block == "session" else "day")
        grouped[key].append(trade["net_money"] - (cost_multiplier - 1.) * trade["transaction_costs"])
    blocks = list(grouped.values())
    result = dict(iterations=iterations, block=block, block_length=block_length, block_count=len(blocks),
        minimum_block_trades=min(map(len, blocks), default=0), evidence="INSUFFICIENT_EVIDENCE",
        assumptions="fixed cash outcomes; contiguous market blocks retain cross-symbol clusters; no price-path or policy rerun",
        p95_max_dd_pct=None, median_return_pct=None, ruin_probability=None)
    if not blocks:
        return result
    rng = np.random.default_rng(seed)
    drawdowns, returns, ruins = [], [], []
    length = min(block_length, len(blocks))
    for _ in range(iterations):
        selected = []
        while len(selected) < len(blocks):
            start = int(rng.integers(len(blocks)))
            selected.extend(blocks[(start + j) % len(blocks)] for j in range(length))
        pnl = [p for market_block in selected[:len(blocks)] for p in market_block]
        equity = initial_equity + np.r_[0., np.cumsum(pnl)]
        peaks = np.maximum.accumulate(equity)
        drawdowns.append(float(np.max((peaks - equity) / peaks * 100)))
        returns.append(float((equity[-1] / initial_equity - 1.) * 100))
        ruins.append(bool(np.min(equity) <= 0))
    result.update(p95_max_dd_pct=float(np.percentile(drawdowns, 95)),
                  median_return_pct=float(np.median(returns)), ruin_probability=float(np.mean(ruins)))
    return result
