"""Shared M1 -> M5/M15 resampling and timeframe-aware HTF scaling helpers."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import median

from backend.core.models import Bar

TIMEFRAME_MINUTES: dict[str, int] = {"M1": 1, "M5": 5, "M15": 15}

TIMEFRAME_PROFILES: dict[str, dict[str, int]] = {
    "M1": {
        "min_train_setups": 24,
        "min_oos_setups": 10,
        "min_oos_eval_trades": 10,
        "min_oos_warn_setups": 100,
        "min_unseen_val_bars": 60,
        "gov_min_demote": 25,
        "gov_min_promote": 25,
        "gov_probation_trades": 10,
        "gov_rolling_window": 35,
        "filter_min_samples": 30,
        "oos_min_trades": 20,
        "max_hold_min": 240,
    },
    "M5": {
        "min_train_setups": 20,
        "min_oos_setups": 10,
        "min_oos_eval_trades": 10,
        "min_oos_warn_setups": 45,
        "min_unseen_val_bars": 120,
        "gov_min_demote": 20,
        "gov_min_promote": 18,
        "gov_probation_trades": 7,
        "gov_rolling_window": 30,
        "filter_min_samples": 20,
        "oos_min_trades": 15,
        "max_hold_min": 240,
    },
    "M15": {
        "min_train_setups": 16,
        "min_oos_setups": 8,
        "min_oos_eval_trades": 8,
        "min_oos_warn_setups": 20,
        "min_unseen_val_bars": 160,
        "gov_min_demote": 15,
        "gov_min_promote": 12,
        "gov_probation_trades": 5,
        "gov_rolling_window": 25,
        "filter_min_samples": 15,
        "oos_min_trades": 12,
        "max_hold_min": 360,
    },
}


def timeframe_profile(tf: str | None) -> dict[str, int]:
    """Sample, OOS, Governor, and hold thresholds calibrated for M1 / M5 / M15 trade frequency."""
    return dict(TIMEFRAME_PROFILES[normalize_timeframe(tf)])


def normalize_timeframe(tf: str | None) -> str:
    val = str(tf or "M1").strip().upper()
    return val if val in TIMEFRAME_MINUTES else "M1"


def timeframe_minutes(tf: str | None) -> int:
    return TIMEFRAME_MINUTES[normalize_timeframe(tf)]


def htf_group_bars(tf: str | None) -> tuple[int, int]:
    """Return (lower_htf_bars, upper_htf_bars) expressed in primary-bar multiples.

    - M1  -> M15 (15 bars) and H1 (60 bars)
    - M5  -> M15 (3 bars)  and H1 (12 bars)
    - M15 -> H1  (4 bars)  and H4 (16 bars)
    """
    norm = normalize_timeframe(tf)
    if norm == "M15":
        return 4, 16
    if norm == "M5":
        return 3, 12
    return 15, 60


def infer_bar_minutes(bars: Sequence[Bar]) -> int:
    """Infer bar spacing in minutes from adjacent bar timestamps (defaults to 1)."""
    if len(bars) < 2:
        return 1
    diffs = [bars[i].timestamp - bars[i - 1].timestamp for i in range(1, min(len(bars), 40)) if bars[i].timestamp > bars[i - 1].timestamp]
    if not diffs:
        return 1
    step_min = max(1, round(min(diffs) / 60.0))
    if step_min >= 12:
        return 15
    if step_min >= 4:
        return 5
    return 1


def resample_m1_bars(bars: Sequence[Bar], timeframe: str) -> list[Bar]:
    """Resample chronological M1 bars into completed bars of ``timeframe`` (M1/M5/M15)."""
    tf = normalize_timeframe(timeframe)
    if tf == "M1":
        return list(bars)
    if not bars:
        return []

    tf_min = TIMEFRAME_MINUTES[tf]
    step_sec = tf_min * 60
    min_bucket_bars = max(1, tf_min // 2)

    buckets: list[tuple[int, list[Bar]]] = []
    cur_key: int | None = None
    cur_grp: list[Bar] = []
    for b in bars:
        k = (b.timestamp // step_sec) * step_sec
        if cur_key is None or k != cur_key:
            if cur_grp:
                buckets.append((cur_key, cur_grp))
            cur_key = k
            cur_grp = [b]
        else:
            cur_grp.append(b)
    if cur_grp and cur_key is not None:
        buckets.append((cur_key, cur_grp))

    out: list[Bar] = []
    last_idx = len(buckets) - 1
    for idx, (bucket_ts, grp) in enumerate(buckets):
        if idx == last_idx:
            # Final bucket is completed only when its closing minute closed (or full count arrived)
            is_complete = ((grp[-1].timestamp + 60) % step_sec == 0) or len(grp) >= tf_min
            if not is_complete:
                continue
        if len(grp) < min_bucket_bars:
            continue
        out.append(
            Bar(
                symbol=grp[0].symbol,
                timeframe=tf,
                timestamp=bucket_ts,
                open=grp[0].open,
                high=max(x.high for x in grp),
                low=min(x.low for x in grp),
                close=grp[-1].close,
                volume=sum(x.volume for x in grp),
                spread_points=float(median(x.spread_points for x in grp)),
            )
        )
    return out
