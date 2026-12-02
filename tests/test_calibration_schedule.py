from __future__ import annotations

from datetime import datetime, timezone

from backend.core.config import EvolutionConfig
from backend.evolution.schedule import (
    parse_utc_timestamp,
    schedule_summary,
    seconds_until_next_calibration,
)


def test_weekly_schedule_targets_next_saturday_02_utc():
    # Wednesday 2026-12-02 10:00 UTC -> Saturday 2026-12-05 02:00 UTC
    now = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)
    evo = EvolutionConfig(schedule_mode="weekly", schedule_weekday_utc=5, schedule_hour_utc=2)
    wait_s, nxt = seconds_until_next_calibration(evo, now_utc=now)
    assert nxt == datetime(2026, 12, 5, 2, 0, tzinfo=timezone.utc)
    assert wait_s == (nxt - now).total_seconds()

    # Right at Saturday 02:00:00 UTC -> jumps 7 days to next Saturday (avoids double-fire)
    at_slot = datetime(2026, 12, 5, 2, 0, tzinfo=timezone.utc)
    _, nxt2 = seconds_until_next_calibration(evo, now_utc=at_slot)
    assert nxt2 == datetime(2026, 12, 12, 2, 0, tzinfo=timezone.utc)

    info = schedule_summary(evo, now_utc=now)
    assert info["mode"] == "weekly"
    assert info["label"] == "Weekly weekend refresh (Sat 02:00 UTC)"
    assert info["next_run_utc"] == "2026-12-05 02:00 UTC"


def test_daily_schedule_rolls_over_past_hour():
    evo = EvolutionConfig(schedule_mode="daily", schedule_hour_utc=2)
    before = datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc)
    _, nxt1 = seconds_until_next_calibration(evo, now_utc=before)
    assert nxt1 == datetime(2026, 12, 2, 2, 0, tzinfo=timezone.utc)

    after = datetime(2026, 12, 2, 5, 0, tzinfo=timezone.utc)
    _, nxt2 = seconds_until_next_calibration(evo, now_utc=after)
    assert nxt2 == datetime(2026, 12, 3, 2, 0, tzinfo=timezone.utc)


def test_monthly_schedule_handles_year_rollover():
    evo = EvolutionConfig(schedule_mode="monthly", schedule_hour_utc=2)
    dec = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)
    _, nxt = seconds_until_next_calibration(evo, now_utc=dec)
    assert nxt == datetime(2027, 1, 1, 2, 0, tzinfo=timezone.utc)


def test_custom_days_anchors_to_last_run_and_handles_restart_overdue():
    evo = EvolutionConfig(schedule_mode="custom_days", schedule_custom_days=3, schedule_hour_utc=2)
    last_run = parse_utc_timestamp("2026-12-01 19:21:34 UTC")
    assert last_run == datetime(2026, 12, 1, 19, 21, 34, tzinfo=timezone.utc)

    # 1 day later -> next run is 2026-12-04 02:00 UTC (survives restart!)
    now = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)
    _, nxt = seconds_until_next_calibration(evo, now_utc=now, last_run_utc=last_run)
    assert nxt == datetime(2026, 12, 4, 2, 0, tzinfo=timezone.utc)

    # If PC was off past 2026-12-04 -> overdue triggers within 60s
    overdue_now = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    wait_s, _ = seconds_until_next_calibration(evo, now_utc=overdue_now, last_run_utc=last_run)
    assert wait_s == 60.0
