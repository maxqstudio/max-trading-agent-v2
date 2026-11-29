"""Group observations atomically so no candle close can fund an earlier open."""
from collections import defaultdict

from backend.evolution.experience_integrity import fingerprint
from backend.evolution.replay_market import ReplayMarket


class PortfolioMarket(ReplayMarket):
    def __init__(self, bars, specs, ticks=None):
        super().__init__(bars, specs, ticks)
        timeline = defaultdict(lambda: dict(closes=[], quotes=[], scans=[]))
        for event in self.events:
            if event["mode"] == "M1_OHLC_STOP_FIRST":
                timeline[event["time_ms"]]["closes"].append(event)
                timeline[event["time_ms"]]["scans"].append(event)
                opening = {**event, "time_ms": event["start_ms"], "high": event["open"],
                           "low": event["open"], "close": event["open"], "defer_policy_decision": True}
                opening.pop("last", None)
                timeline[event["start_ms"]]["quotes"].append(opening)
            else:
                timeline[event["time_ms"]]["quotes"].append(event)
                timeline[event["time_ms"]]["scans"].append(event)
        self.events = [dict(time_ms=stamp, **{k: sorted(v, key=lambda e: (e["symbol"], e["ordinal"]))
                                          for k, v in group.items()}) for stamp, group in sorted(timeline.items())]
        self.manifest.update(events_hash=fingerprint(self.events), event_count=len(self.events),
            chronology="atomic timestamp: completed intervals; observed quotes; safety; signals/reservations; fills",
            ohlc_assumptions="recorded spread; interval outcomes realized only at close; adverse gaps; stop first; conservative capital release")
