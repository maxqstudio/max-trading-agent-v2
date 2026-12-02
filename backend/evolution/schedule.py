"""Wall-clock UTC calibration schedule helpers (daily, weekly, monthly, custom_days).

All modes survive restarts:
- ``weekly`` (default): every Saturday 02:00 UTC (market closed)
- ``daily``: every day at ``schedule_hour_utc``:00 UTC
- ``monthly``: 1st day of each month at ``schedule_hour_utc``:00 UTC
- ``custom_days``: every N days anchored to ``last_run_utc`` (or now if none) at ``schedule_hour_utc``:00 UTC
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from backend.core.config import EvolutionConfig

_DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def parse_utc_timestamp(raw: str | None) -> datetime | None:
    if not raw:
        return None
    txt = raw.strip().replace(" UTC", "").replace("Z", "")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(txt[:19], fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def seconds_until_next_calibration(
    evo: EvolutionConfig,
    now_utc: datetime | None = None,
    *,
    last_run_utc: datetime | None = None,
    min_lead_seconds: float = 60.0,
) -> tuple[float, datetime]:
    """Return ``(wait_seconds, next_run_utc)`` for the configured calibration schedule."""
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    else:
        now = now.astimezone(timezone.utc)

    mode = getattr(evo, "schedule_mode", "weekly")
    hour = max(0, min(23, int(getattr(evo, "schedule_hour_utc", 2))))

    if mode == "daily":
        candidate = now.replace(hour=hour, minute=0, second=0, microsecond=0)
        if (candidate - now).total_seconds() < min_lead_seconds:
            candidate += timedelta(days=1)
        return (candidate - now).total_seconds(), candidate

    if mode == "monthly":
        candidate = now.replace(day=1, hour=hour, minute=0, second=0, microsecond=0)
        if (candidate - now).total_seconds() < min_lead_seconds:
            year = candidate.year + (1 if candidate.month == 12 else 0)
            month = 1 if candidate.month == 12 else candidate.month + 1
            candidate = candidate.replace(year=year, month=month, day=1)
        return (candidate - now).total_seconds(), candidate

    if mode == "custom_days":
        days = max(1, min(30, int(getattr(evo, "schedule_custom_days", 3))))
        anchor = last_run_utc.astimezone(timezone.utc) if last_run_utc else now
        candidate = (anchor + timedelta(days=days)).replace(hour=hour, minute=0, second=0, microsecond=0)
        if last_run_utc is not None and candidate <= now:
            # Overdue after restart: run shortly (min_lead_seconds)
            return min_lead_seconds, now + timedelta(seconds=min_lead_seconds)
        while (candidate - now).total_seconds() < min_lead_seconds:
            candidate += timedelta(days=days)
        return (candidate - now).total_seconds(), candidate

    # Default: "weekly" (Sat 02:00 UTC)
    target_day = int(getattr(evo, "schedule_weekday_utc", 5)) % 7
    days_ahead = (target_day - now.weekday()) % 7
    candidate = now.replace(hour=hour, minute=0, second=0, microsecond=0) + timedelta(days=days_ahead)
    if (candidate - now).total_seconds() < min_lead_seconds:
        candidate += timedelta(days=7)
    return (candidate - now).total_seconds(), candidate


def schedule_summary(
    evo: EvolutionConfig,
    now_utc: datetime | None = None,
    *,
    last_run_utc: datetime | None = None,
) -> dict[str, Any]:
    """Human-readable schedule metadata for the API & UI."""
    mode = getattr(evo, "schedule_mode", "weekly")
    hour = max(0, min(23, int(getattr(evo, "schedule_hour_utc", 2))))
    wait_s, nxt = seconds_until_next_calibration(evo, now_utc=now_utc, last_run_utc=last_run_utc)

    if mode == "daily":
        label = f"Daily ({hour:02d}:00 UTC)"
    elif mode == "monthly":
        label = f"Monthly (1st, {hour:02d}:00 UTC)"
    elif mode == "custom_days":
        days = max(1, min(30, int(getattr(evo, "schedule_custom_days", 3))))
        label = f"Every {days} day{'s' if days > 1 else ''} ({hour:02d}:00 UTC)"
    else:
        day = int(getattr(evo, "schedule_weekday_utc", 5)) % 7
        label = f"Weekly weekend refresh ({_DAY_NAMES[day]} {hour:02d}:00 UTC)"

    return {
        "mode": mode,
        "label": label,
        "next_run_utc": nxt.strftime("%Y-%m-%d %H:%M UTC"),
        "seconds_until_next": max(0, round(wait_s)),
    }
