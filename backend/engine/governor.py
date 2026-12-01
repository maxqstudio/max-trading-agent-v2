"""Deterministic (non-LLM) Statistical Strategy & Risk-Throttle Governor.

Tracks rolling R-multiple performance per strategy and account drawdown:
- ACTIVE (100% risk) -> SHADOW_ONLY (0% main risk; virtual shadow tracking continues) when bleeding.
- SHADOW_ONLY -> PROBATION (50% risk) once cooldown elapses AND virtual shadow trades recover.
- PROBATION -> ACTIVE (100% risk) after completing probation trades without bleeding.
- Account Risk Throttle: NORMAL (100%) -> THROTTLED (50%) -> SHADOW_WATCH (0%) on rolling DD.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from backend.core.config import GovernorConfig
from backend.core.models import Side, TradeSignal
from backend.engine.exit_policy import ProfitLock, evaluate as evaluate_exit

VALID_STRATEGY_STATES = ("ACTIVE", "PROBATION", "SHADOW_ONLY")


def _summarize_rs(rs: list[float], risk_per_trade_pct: float = 0.5) -> dict[str, float]:
    n = len(rs)
    if n == 0:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "exp_r": 0.0, "net_r": 0.0, "max_dd_pct": 0.0}
    wins = [r for r in rs if r > 0]
    losses = [-r for r in rs if r <= 0]
    gw = sum(wins)
    gl = sum(losses)
    pf = gw / gl if gl > 1e-9 else (3.0 if gw > 0 else 0.0)
    eq = 100.0
    peak = 100.0
    max_dd = 0.0
    step = max(0.05, risk_per_trade_pct) / 100.0
    for r in rs:
        eq = max(1.0, eq * (1.0 + step * r))
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak * 100.0)
    return {
        "n": n,
        "wr": round(len(wins) / n, 4),
        "pf": round(min(pf, 9.99), 3),
        "exp_r": round(sum(rs) / n, 4),
        "net_r": round(sum(rs), 3),
        "max_dd_pct": round(max_dd, 2),
    }


@dataclass
class StrategyGovRecord:
    strategy_id: str
    state: str = "ACTIVE"  # ACTIVE | PROBATION | SHADOW_ONLY
    state_changed_ts: int = 0
    last_reason: str = "Initial active state"
    rolling_rs: list[float] = field(default_factory=list)
    shadow_rs: list[float] = field(default_factory=list)
    probation_rs: list[float] = field(default_factory=list)
    last_oos: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "state": self.state,
            "state_changed_ts": self.state_changed_ts,
            "last_reason": self.last_reason,
            "rolling_rs": [round(x, 4) for x in self.rolling_rs[-60:]],
            "shadow_rs": [round(x, 4) for x in self.shadow_rs[-60:]],
            "probation_rs": [round(x, 4) for x in self.probation_rs[-30:]],
            "last_oos": self.last_oos,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StrategyGovRecord":
        st = str(d.get("state", "ACTIVE"))
        if st not in VALID_STRATEGY_STATES:
            st = "ACTIVE"
        return cls(
            strategy_id=str(d["strategy_id"]),
            state=st,
            state_changed_ts=int(d.get("state_changed_ts", 0)),
            last_reason=str(d.get("last_reason", "")),
            rolling_rs=[float(x) for x in d.get("rolling_rs", [])][-60:],
            shadow_rs=[float(x) for x in d.get("shadow_rs", [])][-60:],
            probation_rs=[float(x) for x in d.get("probation_rs", [])][-30:],
            last_oos=d.get("last_oos"),
        )


@dataclass
class VirtualShadowTrade:
    symbol: str
    strategy_id: str
    side: str
    entry_price: float
    sl: float
    tp: float
    risk_dist: float
    open_ts: int
    max_hold_sec: int = 14400
    comm_r: float = 0.04
    initial_sl: float = 0.0
    mfe_r: float = 0.0
    spread_px: float = 0.0
    comm_px: float = 0.0

    def __post_init__(self) -> None:
        if self.initial_sl <= 0:
            self.initial_sl = self.sl


class StatisticalGovernor:
    """Zero-LLM statistical governor for strategy ON/OFF (via SHADOW_ONLY) and account DD throttle."""

    def __init__(self, config: GovernorConfig, strategy_ids: list[str] | None = None) -> None:
        self.config = config
        self.records: dict[str, StrategyGovRecord] = {}
        for sid in strategy_ids or []:
            self.records[sid] = StrategyGovRecord(strategy_id=sid)
        self.account_state: str = "NORMAL"  # NORMAL | THROTTLED | SHADOW_WATCH
        self.account_dd_pct: float = 0.0
        self.peak_equity: float = 0.0
        self.current_equity: float = 0.0
        self.account_state_ts: int = 0
        self.account_reason: str = "Normal equity drawdown"
        self.last_oos_audit_utc: str = ""
        self.events: list[dict[str, Any]] = []
        self._virtual_open: dict[str, VirtualShadowTrade] = {}  # key = f"{symbol}:{strategy_id}"

    def ensure_strategies(self, strategy_ids: list[str]) -> None:
        for sid in strategy_ids:
            if sid not in self.records:
                self.records[sid] = StrategyGovRecord(strategy_id=sid)

    def _push_event(self, target: str, old_state: str, new_state: str, reason: str, ts: int, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
        ev = {
            "timestamp": ts,
            "target": target,
            "old_state": old_state,
            "new_state": new_state,
            "reason": reason,
            "metrics": metrics or {},
        }
        self.events.insert(0, ev)
        del self.events[50:]
        return ev

    # --- Entry gating & risk scaling ---

    def allow_main_entry(self, strategy_id: str) -> tuple[bool, str, str]:
        """Return (allowed, reason_code, detail) for main Paper/MT5 execution."""
        if not self.config.enabled:
            return True, "", ""
        if self.config.risk_throttle_enabled and self.account_state == "SHADOW_WATCH":
            return False, "GOVERNOR_SHADOW_WATCH", f"Account DD throttle in SHADOW_WATCH ({self.account_dd_pct:.2f}%)"
        rec = self.records.get(strategy_id)
        if rec is None:
            return True, "", ""
        if rec.state == "SHADOW_ONLY":
            return False, "GOVERNOR_SHADOW_ONLY", f"Strategy {strategy_id} in SHADOW_ONLY ({rec.last_reason})"
        return True, "", ""

    def risk_multiplier(self, strategy_id: str) -> float:
        """Never raises risk (>1.0); reduces size for PROBATION or account THROTTLED."""
        if not self.config.enabled:
            return 1.0
        mult = 1.0
        rec = self.records.get(strategy_id)
        if rec is not None:
            if rec.state == "SHADOW_ONLY":
                return 0.0
            if rec.state == "PROBATION":
                mult = min(mult, max(0.1, min(1.0, float(self.config.probation_risk_mult))))
        if self.config.risk_throttle_enabled:
            if self.account_state == "SHADOW_WATCH":
                return 0.0
            if self.account_state == "THROTTLED":
                mult = min(mult, 0.5)
        return round(mult, 3)

    # --- Virtual shadow recovery tracker for SHADOW_ONLY strategies ---

    def track_shadow_signal(
        self,
        sig: TradeSignal,
        entry_price: float,
        now_sec: int,
        max_hold_min: int = 240,
        comm_r: float = 0.04,
        spread_px: float = 0.0,
        comm_px: float = 0.0,
    ) -> None:
        """Track a virtual trade when a SHADOW_ONLY strategy triggers a signal so recovery is measured 24/7."""
        if not self.config.enabled:
            return
        rec = self.records.get(sig.strategy_id)
        if rec is None or rec.state != "SHADOW_ONLY":
            return
        key = f"{sig.symbol}:{sig.strategy_id}"
        if key in self._virtual_open:
            return
        risk_dist = abs(entry_price - sig.sl_price)
        if risk_dist <= 1e-9:
            return
        self._virtual_open[key] = VirtualShadowTrade(
            symbol=sig.symbol,
            strategy_id=sig.strategy_id,
            side=sig.side.value,
            entry_price=entry_price,
            sl=sig.sl_price,
            tp=sig.tp_price,
            risk_dist=risk_dist,
            open_ts=now_sec,
            max_hold_sec=max(1440, int(max_hold_min) * 60),
            comm_r=comm_r,
            initial_sl=sig.sl_price,
            spread_px=spread_px,
            comm_px=comm_px,
        )

    def step_virtual_shadow(
        self,
        symbol: str,
        bid: float,
        ask: float,
        now_sec: int,
        *,
        exit_policy: ProfitLock | None = None,
        spread_px: float = 0.0,
        comm_px: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Update ProfitLock on virtual SHADOW_ONLY trades and close on SL/LOCK/TP/timeout."""
        events: list[dict[str, Any]] = []
        to_close: list[tuple[str, float]] = []
        for key, vt in list(self._virtual_open.items()):
            if vt.symbol != symbol:
                continue
            side_enum = Side(vt.side)
            px = bid if side_enum == Side.BUY else ask
            if px <= 0:
                continue
            cur_r = ((px - vt.entry_price) if side_enum == Side.BUY else (vt.entry_price - px)) / max(vt.risk_dist, 1e-12)
            vt.mfe_r = max(vt.mfe_r, cur_r)
            if exit_policy is not None:
                action, new_sl = evaluate_exit(
                    exit_policy,
                    side=side_enum,
                    entry=vt.entry_price,
                    risk=vt.risk_dist,
                    price=px,
                    peak_r=vt.mfe_r,
                    sl=vt.sl,
                    spread_px=spread_px if spread_px > 0 else vt.spread_px,
                    commission_px=comm_px if comm_px > 0 else vt.comm_px,
                )
                if action == "MOVE_SL":
                    vt.sl = new_sl
            hit_sl = (side_enum == Side.BUY and px <= vt.sl) or (side_enum == Side.SELL and px >= vt.sl)
            hit_tp = (side_enum == Side.BUY and px >= vt.tp) or (side_enum == Side.SELL and px <= vt.tp)
            timed_out = (now_sec - vt.open_ts) >= vt.max_hold_sec
            if hit_sl:
                exit_px = vt.sl
            elif hit_tp:
                exit_px = vt.tp
            elif timed_out:
                exit_px = px
            else:
                continue
            raw_r = ((exit_px - vt.entry_price) / vt.risk_dist) if side_enum == Side.BUY else ((vt.entry_price - exit_px) / vt.risk_dist)
            to_close.append((key, raw_r - vt.comm_r))
        for key, net_r in to_close:
            vt = self._virtual_open.pop(key, None)
            if vt is not None:
                ev = self.record_trade(vt.strategy_id, net_r, now_sec, is_shadow_only=True)
                if ev:
                    events.append(ev)
        return events

    # --- Core statistical transitions ---

    def _cooldown_remaining_sec(self, rec: StrategyGovRecord, now_sec: int) -> int:
        if rec.state_changed_ts <= 0:
            return 0
        rem = (rec.state_changed_ts + max(0, int(self.config.cooldown_hours)) * 3600) - now_sec
        return max(0, rem)

    def _should_demote(self, stats: dict[str, float]) -> tuple[bool, str]:
        cfg = self.config
        if stats["n"] < cfg.min_trades_demote:
            return False, ""
        reasons: list[str] = []
        if stats["pf"] < cfg.demote_pf_below:
            reasons.append(f"PF {stats['pf']:.2f} < {cfg.demote_pf_below:.2f}")
        if stats["exp_r"] < cfg.demote_exp_below:
            reasons.append(f"Exp {stats['exp_r']:+.3f}R < {cfg.demote_exp_below:+.2f}R")
        if stats["max_dd_pct"] > cfg.demote_max_dd_pct:
            reasons.append(f"MaxDD {stats['max_dd_pct']:.1f}% > {cfg.demote_max_dd_pct:.1f}%")
        if not reasons:
            return False, ""
        return True, f"{int(stats['n'])}t: " + ", ".join(reasons)

    def _should_promote(self, stats: dict[str, float]) -> tuple[bool, str]:
        cfg = self.config
        if stats["n"] < cfg.min_trades_promote:
            return False, ""
        if (
            stats["pf"] >= cfg.promote_pf_above
            and stats["exp_r"] >= cfg.promote_exp_above
            and stats["max_dd_pct"] <= cfg.promote_max_dd_pct
        ):
            return True, f"Shadow recovery {int(stats['n'])}t: PF {stats['pf']:.2f}, Exp {stats['exp_r']:+.3f}R, DD {stats['max_dd_pct']:.1f}%"
        return False, ""

    def record_trade(self, strategy_id: str, net_r: float, now_sec: int | None = None, *, is_shadow_only: bool = False) -> dict[str, Any] | None:
        """Record a closed trade outcome and evaluate state transitions."""
        ts = int(now_sec if now_sec is not None else time.time())
        self.ensure_strategies([strategy_id])
        rec = self.records[strategy_id]
        win = max(10, int(self.config.rolling_window_trades))

        if rec.state == "SHADOW_ONLY" or is_shadow_only:
            rec.shadow_rs.append(float(net_r))
            rec.shadow_rs = rec.shadow_rs[-win:]
            rec.rolling_rs.append(float(net_r))
            rec.rolling_rs = rec.rolling_rs[-win:]
            if not self.config.enabled or rec.state != "SHADOW_ONLY":
                return None
            if self._cooldown_remaining_sec(rec, ts) > 0:
                return None
            sh_stats = _summarize_rs(rec.shadow_rs)
            ok, why = self._should_promote(sh_stats)
            if ok:
                old = rec.state
                rec.state = "PROBATION" if self.config.probation_trades > 0 else "ACTIVE"
                rec.state_changed_ts = ts
                rec.probation_rs.clear()
                rec.last_reason = why
                return self._push_event(strategy_id, old, rec.state, why, ts, sh_stats)
            return None

        # ACTIVE or PROBATION trade
        rec.rolling_rs.append(float(net_r))
        rec.rolling_rs = rec.rolling_rs[-win:]
        if not self.config.enabled:
            return None

        if rec.state == "PROBATION":
            rec.probation_rs.append(float(net_r))
            if len(rec.probation_rs) >= max(1, int(self.config.probation_trades)):
                p_stats = _summarize_rs(rec.probation_rs)
                old = rec.state
                if p_stats["pf"] >= 1.0 and p_stats["exp_r"] >= 0.0:
                    rec.state = "ACTIVE"
                    rec.state_changed_ts = ts
                    rec.last_reason = f"Probation passed ({int(p_stats['n'])}t: PF {p_stats['pf']:.2f}, Exp {p_stats['exp_r']:+.3f}R)"
                else:
                    rec.state = "SHADOW_ONLY"
                    rec.state_changed_ts = ts
                    rec.shadow_rs.clear()
                    rec.last_reason = f"Probation failed ({int(p_stats['n'])}t: PF {p_stats['pf']:.2f}, Exp {p_stats['exp_r']:+.3f}R)"
                rec.probation_rs.clear()
                return self._push_event(strategy_id, old, rec.state, rec.last_reason, ts, p_stats)
            return None

        # ACTIVE -> check demotion
        if self._cooldown_remaining_sec(rec, ts) > 0:
            return None
        stats = _summarize_rs(rec.rolling_rs)
        bad, why = self._should_demote(stats)
        if bad:
            old = rec.state
            rec.state = "SHADOW_ONLY"
            rec.state_changed_ts = ts
            rec.shadow_rs.clear()
            rec.last_reason = why
            return self._push_event(strategy_id, old, rec.state, why, ts, stats)
        return None

    def evaluate_from_oos(
        self,
        by_strategy: list[dict[str, Any]],
        now_sec: int | None = None,
        *,
        audit_utc: str = "",
    ) -> list[dict[str, Any]]:
        """Evaluate strategies directly from an OOS audit breakdown (useful on cold start & post-calibration)."""
        ts = int(now_sec if now_sec is not None else time.time())
        if audit_utc:
            self.last_oos_audit_utc = str(audit_utc)
        transitions: list[dict[str, Any]] = []
        for row in by_strategy:
            sid = str(row.get("group", "")).strip()
            if not sid:
                continue
            self.ensure_strategies([sid])
            rec = self.records[sid]
            stats = {
                "n": int(row.get("total_trades", 0)),
                "wr": float(row.get("win_rate", 0.0)),
                "pf": float(row.get("profit_factor", 0.0)),
                "exp_r": float(row.get("expectancy_r", 0.0)),
                "max_dd_pct": float(row.get("max_drawdown_pct", 0.0)),
            }
            rec.last_oos = stats
            if not self.config.enabled:
                continue
            bad, why_bad = self._should_demote(stats)
            good, why_good = self._should_promote(stats)
            if bad and rec.state != "SHADOW_ONLY":
                old = rec.state
                rec.state = "SHADOW_ONLY"
                rec.state_changed_ts = ts
                rec.shadow_rs.clear()
                rec.last_reason = f"OOS Audit {why_bad}"
                transitions.append(self._push_event(sid, old, "SHADOW_ONLY", rec.last_reason, ts, stats))
            elif good and rec.state == "SHADOW_ONLY":
                old = rec.state
                rec.state = "PROBATION" if self.config.probation_trades > 0 else "ACTIVE"
                rec.state_changed_ts = ts
                rec.probation_rs.clear()
                rec.last_reason = f"OOS Audit {why_good}"
                transitions.append(self._push_event(sid, old, rec.state, rec.last_reason, ts, stats))
        return transitions

    def update_account_equity(
        self,
        equity: float,
        now_sec: int | None = None,
        *,
        baseline_equity: float = 0.0,
    ) -> dict[str, Any] | None:
        """Track monotonic peak equity (never resets at 00:00 UTC) and update DD brake."""
        eq = float(equity)
        if eq <= 0:
            return None
        if self.peak_equity <= 0:
            self.peak_equity = max(eq, float(baseline_equity))
        else:
            self.peak_equity = max(self.peak_equity, eq)
        self.current_equity = round(eq, 2)
        dd_pct = max(0.0, ((self.peak_equity - eq) / self.peak_equity) * 100.0)
        return self.update_account_dd(dd_pct, now_sec)

    def update_account_dd(self, rolling_dd_pct: float, now_sec: int | None = None) -> dict[str, Any] | None:
        """Update account-level DD brake: NORMAL -> THROTTLED (50%) -> SHADOW_WATCH (0%)."""
        ts = int(now_sec if now_sec is not None else time.time())
        dd = max(0.0, float(rolling_dd_pct))
        self.account_dd_pct = round(dd, 2)
        if not self.config.enabled or not self.config.risk_throttle_enabled:
            return None
        old = self.account_state
        new = old
        reason = ""
        if dd >= self.config.shadow_watch_dd_pct:
            new = "SHADOW_WATCH"
            reason = f"Account rolling DD {dd:.2f}% >= {self.config.shadow_watch_dd_pct:.1f}% (main entries paused)"
        elif dd >= self.config.throttle_dd_pct:
            if old != "SHADOW_WATCH" or dd < self.config.shadow_watch_dd_pct * 0.75:
                new = "THROTTLED"
                reason = f"Account rolling DD {dd:.2f}% >= {self.config.throttle_dd_pct:.1f}% (risk scaled to 50%)"
        elif dd <= self.config.throttle_recover_dd_pct and old != "NORMAL":
            new = "NORMAL"
            reason = f"Account rolling DD recovered to {dd:.2f}% <= {self.config.throttle_recover_dd_pct:.1f}%"

        if new != old:
            self.account_state = new
            self.account_state_ts = ts
            self.account_reason = reason
            return self._push_event("ACCOUNT_RISK", old, new, reason, ts, {"dd_pct": self.account_dd_pct})
        return None

    # --- Manual operator overrides ---

    def force_strategy_state(self, strategy_id: str, new_state: str, now_sec: int | None = None) -> dict[str, Any]:
        if new_state not in VALID_STRATEGY_STATES:
            raise ValueError(f"Invalid state: {new_state}")
        ts = int(now_sec if now_sec is not None else time.time())
        self.ensure_strategies([strategy_id])
        rec = self.records[strategy_id]
        old = rec.state
        rec.state = new_state
        rec.state_changed_ts = ts
        if new_state == "SHADOW_ONLY":
            rec.shadow_rs.clear()
        if new_state == "PROBATION":
            rec.probation_rs.clear()
        rec.last_reason = f"Manual operator override ({old} -> {new_state})"
        return self._push_event(strategy_id, old, new_state, rec.last_reason, ts)

    def reset_all(self, now_sec: int | None = None) -> None:
        ts = int(now_sec if now_sec is not None else time.time())
        for rec in self.records.values():
            rec.state = "ACTIVE"
            rec.state_changed_ts = 0
            rec.shadow_rs.clear()
            rec.probation_rs.clear()
            rec.last_reason = "Reset to ACTIVE by operator"
        self.account_state = "NORMAL"
        self.account_state_ts = ts
        self.account_dd_pct = 0.0
        self.peak_equity = self.current_equity if self.current_equity > 0 else 0.0
        self.account_reason = "Reset to NORMAL by operator"
        self._virtual_open.clear()
        self._push_event("GOVERNOR", "RESET", "ACTIVE", "All strategies & risk throttle reset by operator", ts)

    # --- Serialization & UI view ---

    def to_dict(self) -> dict[str, Any]:
        return {
            "account_state": self.account_state,
            "account_dd_pct": self.account_dd_pct,
            "peak_equity": round(self.peak_equity, 2),
            "current_equity": round(self.current_equity, 2),
            "account_state_ts": self.account_state_ts,
            "account_reason": self.account_reason,
            "last_oos_audit_utc": self.last_oos_audit_utc,
            "records": {sid: r.to_dict() for sid, r in self.records.items()},
            "events": self.events[:50],
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        st = str(data.get("account_state", "NORMAL"))
        if st in ("NORMAL", "THROTTLED", "SHADOW_WATCH"):
            self.account_state = st
        self.account_dd_pct = float(data.get("account_dd_pct", 0.0))
        self.peak_equity = float(data.get("peak_equity", 0.0))
        self.current_equity = float(data.get("current_equity", 0.0))
        self.account_state_ts = int(data.get("account_state_ts", 0))
        self.account_reason = str(data.get("account_reason", "Normal equity drawdown"))
        self.last_oos_audit_utc = str(data.get("last_oos_audit_utc", ""))
        for sid, raw in (data.get("records") or {}).items():
            if isinstance(raw, dict):
                self.records[sid] = StrategyGovRecord.from_dict({**raw, "strategy_id": sid})
        raw_events = data.get("events")
        if isinstance(raw_events, list):
            self.events = raw_events[:50]

    def view(self, strategies_cfg: dict[str, dict[str, Any]], now_sec: int | None = None) -> dict[str, Any]:
        ts = int(now_sec if now_sec is not None else time.time())
        self.ensure_strategies(list(strategies_cfg.keys()))
        rows: list[dict[str, Any]] = []
        active_cnt = 0
        shadow_cnt = 0
        probation_cnt = 0
        for sid, scfg in strategies_cfg.items():
            rec = self.records[sid]
            manual_disabled = scfg.get("enabled") is False
            effective_state = "MANUAL_OFF" if manual_disabled else rec.state
            if effective_state == "ACTIVE":
                active_cnt += 1
            elif effective_state == "PROBATION":
                probation_cnt += 1
            elif effective_state == "SHADOW_ONLY":
                shadow_cnt += 1
            live_stats = _summarize_rs(rec.rolling_rs)
            shadow_stats = _summarize_rs(rec.shadow_rs)
            rem_h = round(self._cooldown_remaining_sec(rec, ts) / 3600.0, 1)
            rows.append(
                {
                    "strategy_id": sid,
                    "state": effective_state,
                    "manual_disabled": manual_disabled,
                    "risk_mult": 0.0 if manual_disabled else self.risk_multiplier(sid),
                    "rolling": live_stats,
                    "shadow_recovery": shadow_stats,
                    "last_oos": rec.last_oos,
                    "probation_done": len(rec.probation_rs),
                    "probation_target": self.config.probation_trades,
                    "cooldown_remaining_h": rem_h,
                    "last_reason": "Manually turned OFF in Strategies & Filters" if manual_disabled else rec.last_reason,
                    "virtual_open": any(k.endswith(f":{sid}") for k in self._virtual_open),
                }
            )
        all_shadow = (active_cnt + probation_cnt) == 0 and shadow_cnt > 0
        eff_account = "SHADOW_WATCH" if (self.account_state == "SHADOW_WATCH" or all_shadow) else self.account_state
        return {
            "config": self.config.model_dump(),
            "account_state": eff_account,
            "account_dd_pct": self.account_dd_pct,
            "account_reason": "All enabled strategies are in SHADOW_ONLY — monitoring recovery" if all_shadow else self.account_reason,
            "summary": {
                "active": active_cnt,
                "probation": probation_cnt,
                "shadow_only": shadow_cnt,
                "virtual_open_trades": len(self._virtual_open),
            },
            "strategies": rows,
            "events": self.events[:30],
        }
