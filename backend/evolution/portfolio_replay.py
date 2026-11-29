"""Offline shared-account evaluation using the Phase 02 execution lifecycle."""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import math

from pydantic import BaseModel, ConfigDict, Field

from backend.core.models import AccountState, LivePosition
from backend.engine.hitrun_stop import money_per_price
from backend.evolution.experience_integrity import fingerprint
from backend.evolution.portfolio_market import PortfolioMarket
from backend.evolution.replay_metrics import record_metrics
from backend.evolution.replay_policies import ReplayPolicies
from backend.evolution.rl_replay import HistoricalRLReplay
from backend.features.regime import classify_regime
from backend.features.htf import session_of


class PortfolioAssumptions(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    # Explicit account-currency estimates, never inferred FX/margin conversions.
    margin_per_lot: dict[str, float]
    max_total_risk_pct: float = Field(default=2., gt=0, le=100)
    max_margin_fraction: float = Field(default=1., gt=0, le=1)
    max_quote_age_ms: int = Field(default=90000, gt=0)
    max_drawdown_pct: float = Field(default=10., gt=0, le=100)
    kill_at_ms: int | None = Field(default=None, ge=0)
    reject_probability: float = Field(default=0., ge=0, le=1)
    slippage_jitter_points: float = Field(default=0., ge=0)
    session_cost_multipliers: dict[str, float] = Field(default_factory=dict)
    swap_cost_per_lot_day: dict[str, float] = Field(default_factory=dict)


class PortfolioReplay(HistoricalRLReplay):
    def __init__(self, config, bars, specs, *, assumptions, **kwargs):
        if kwargs.get("mode", "VALIDATION") != "VALIDATION":
            raise ValueError("Portfolio evaluation requires frozen policies")
        kwargs["mode"] = "VALIDATION"
        kwargs["exploration"] = 0.
        self.assumptions = PortfolioAssumptions.model_validate(assumptions)
        if set(bars) - set(self.assumptions.margin_per_lot) or any(
                not math.isfinite(v) or v <= 0 for v in self.assumptions.margin_per_lot.values()):
            raise ValueError("Every symbol needs positive account-currency margin_per_lot")
        if any(not math.isfinite(v) or v < 1 for v in self.assumptions.session_cost_multipliers.values()):
            raise ValueError("Session cost stress multipliers must be finite and >= 1")
        if any(not math.isfinite(v) or v < 0 for v in self.assumptions.swap_cost_per_lot_day.values()):
            raise ValueError("Swap costs must be finite nonnegative estimates")
        source_hash = fingerprint({s: [b.model_dump(mode="json") for b in bs] for s, bs in sorted(bars.items())})
        bars = deepcopy(bars)
        for values in bars.values():
            for bar in values:
                bar.spread_points *= self.assumptions.session_cost_multipliers.get(session_of(bar.timestamp), 1.)
        if kwargs.get("ticks"):
            kwargs["ticks"] = deepcopy(kwargs["ticks"])
            for quotes in kwargs["ticks"].values():
                for tick in quotes:
                    mult = self.assumptions.session_cost_multipliers.get(session_of(tick.timestamp_ms // 1000), 1.)
                    tick.ask = tick.bid + (tick.ask - tick.bid) * mult
        super().__init__(config, bars, specs, **kwargs)
        self.market = PortfolioMarket(self.market.bars, self.specs, kwargs.get("ticks"))
        self.manifest.update(engine="portfolio-v2", market=self.market.manifest,
            original_bars_hash=source_hash,
            portfolio=self.assumptions.model_dump(mode="json"),
            account_assumption="one shared virtual account; explicit static account-currency margin estimates")
        self.run_id = fingerprint(self.manifest)

    def initial_state(self):
        state = super().initial_state()
        capital = self.config.paper.start_equity
        state.update(account=dict(balance=capital, equity=capital, day="", day_start=capital,
            losses=0, cooldown=0, peak=capital, balance_peak=capital, daily_locked=False),
            quotes={}, killed=False, kill_reason="", max_floating_dd_pct=0., max_realized_dd_pct=0.,
            max_open_risk_pct=0., max_margin=0., max_concurrent_positions=0)
        return state

    @staticmethod
    def _positions(state):
        return [p for book in state["books"].values() for p in book if p["account_role"]]

    def _totals(self, state):
        floating, margin, risk = 0., 0., 0.
        for p in self._positions(state):
            quote = state["quotes"].get(p["symbol"])
            if quote:
                price = quote["close"] + (quote["spread"] if p["side"] == "SELL" else 0)
                floating += self._net(p, price, p["volume"])
            margin += self.assumptions.margin_per_lot[p["symbol"]] * p["volume"]
            risk += max(0., (p["entry"] - p["sl"]) * (1 if p["side"] == "BUY" else -1)
                        * money_per_price(self.specs[p["symbol"]]) + self.specs[p["symbol"]].commission_per_lot) * p["volume"]
        return state["account"]["balance"] + floating, margin, risk

    def _entry_context(self, state, event):
        equity, margin, _ = self._totals(state)
        account = state["account"]
        positions = [LivePosition(ticket=i, symbol=p["symbol"], side=p["side"], volume=p["volume"],
                                 open_price=p["entry"], current_price=p["entry"], sl=p["sl"], tp=p["tp"])
                     for i, p in enumerate(self._positions(state))]
        for pending in state["pending"].values():
            reserve = pending.get("reservation")
            if reserve:
                positions.append(LivePosition(ticket=-len(positions)-1, **reserve["position"]))
                margin += reserve["margin"]
        return AccountState(balance=account["balance"], equity=equity, margin=margin,
            free_margin=equity-margin, day_start_equity=account["day_start"]), positions

    def _open(self, state, pending, event, shield, policies, events):
        symbol = event["symbol"]
        def reject(reason):
            events.append(dict(kind="BLOCK", symbol=symbol, reason=reason))
        if state["killed"] or state["account"]["daily_locked"]:
            reject(state["kill_reason"] or "DAILY_DD_LOCKOUT")
            return
        chance = int(fingerprint([self.seed, pending["opportunity"], event["time_ms"], "reject"])[:16], 16) / 2**64
        if not pending.get("reservation_probe") and chance < self.assumptions.reject_probability:
            reject("BROKER_REJECTION")
            return
        if any(event["time_ms"] - q["time_ms"] > self.assumptions.max_quote_age_ms
               for s, q in state["quotes"].items() if any(p["symbol"] == s for p in self._positions(state))):
            reject("STALE_PORTFOLIO_QUOTE")
            return
        count = len(state["books"].get(symbol, []))
        start = len(events)
        state["accounts"][symbol] = state["account"]
        original_slip = self.slippage
        self.slippage = self._slippage(event)
        try:
            super()._open(state, pending, event, shield, policies, events)
        finally:
            self.slippage = original_slip
        added = state["books"].get(symbol, [])[count:]
        selected = next((p for p in added if p["account_role"]), None)
        if selected is None:
            return
        for p in added:
            p["settled"] = 0.
            p["entry_slippage_points"] = p["exit_slip"] = self._slippage(event)
        equity, margin, risk = self._totals(state)
        for other in state["pending"].values():
            reserve = other.get("reservation", {})
            margin += reserve.get("margin", 0.)
            risk += reserve.get("risk", 0.)
        spec = self.specs[symbol]
        legal = all(abs(value / spec.tick_size - round(value / spec.tick_size)) < 1e-6
                    for value in (selected["sl"], selected["tp"]))
        legal &= abs(selected["volume"] / spec.volume_step - round(selected["volume"] / spec.volume_step)) < 1e-6
        reason = ("BROKER_GRID" if not legal else "MARGIN" if margin > equity * self.assumptions.max_margin_fraction
                  else "PORTFOLIO_RISK" if risk > equity * self.assumptions.max_total_risk_pct / 100 + 1e-8 else "")
        if reason:
            state["books"][symbol] = state["books"][symbol][:count]
            del events[start:]
            reject(reason)
            return
        events[-1].update(margin=margin, portfolio_risk=risk, equity=equity,
            entry=selected["entry"], sl=selected["sl"], tp=selected["tp"], side=selected["side"],
            strategy=selected["strategy"], regime=selected["regime"], policy_hash=fingerprint(state["policy"]))

    def _reserve(self, state, event, shield, policies, events):
        symbol = event["symbol"]
        pending = state["pending"].pop(symbol, None)
        if not pending:
            return
        probe = deepcopy(state)
        probe_events = []
        quote = dict(event, start_ms=event["time_ms"], open=event["close"])
        self._open(probe, {**pending, "reservation_probe": True}, quote, shield, policies, probe_events)
        selected = next((p for p in probe["books"].get(symbol, []) if p["account_role"]), None)
        if not selected:
            events.extend(e for e in probe_events if e["kind"] == "BLOCK")
            return
        pending["reservation"] = dict(risk=selected["initial_risk_money"],
            margin=selected["volume"] * self.assumptions.margin_per_lot[symbol],
            position=dict(symbol=symbol, side=selected["side"], volume=selected["volume"],
                          open_price=selected["entry"], current_price=selected["entry"], sl=selected["sl"], tp=selected["tp"]))
        state["pending"][symbol] = pending
        events.append(dict(kind="RESERVE", symbol=symbol, risk=pending["reservation"]["risk"]))

    def _slippage(self, event):
        chance = int(fingerprint([self.seed, event["symbol"], event["time_ms"], "slip"])[:16], 16) / 2**64
        mult = self.assumptions.session_cost_multipliers.get(session_of(event["time_ms"] // 1000), 1.)
        return (self.manifest["slippage_points"] + chance * self.assumptions.slippage_jitter_points) * mult

    def _net(self, p, price, volume):
        original = self.slippage
        self.slippage = p.get("exit_slip", original)
        try:
            return super()._net(p, price, volume) - p.get("swap_accrued", 0.) * volume / p.get("initial_volume", 1.)
        finally:
            self.slippage = original

    def _advance(self, p, event, policies, account, events, force_end):
        elapsed_days = max(0, event["time_ms"] - p["state_ms"]) / 86400000
        swap = self.assumptions.swap_cost_per_lot_day.get(p["symbol"], 0.) * elapsed_days * p["initial_volume"]
        p["swap_accrued"] = p.get("swap_accrued", 0.) + swap
        p["total_cost_money"] = p.get("total_cost_money", 0.) + swap * p["volume"] / p["initial_volume"]
        p["exit_slip"] = self._slippage(event)
        original = self.slippage
        self.slippage = p["exit_slip"]
        start = len(events)
        try:
            closed = super()._advance(p, event, policies, account, events, force_end)
        finally:
            self.slippage = original
        if force_end and event.get("force_reason"):
            for item in events[start:]:
                if item["kind"] == "CLOSE" and item["reason"] == "DATA_END":
                    item["reason"] = event["force_reason"]
        for item in events[start:]:
            if item["kind"] == "CLOSE":
                item.update(open_ms=p["open_ms"], strategy=p["strategy"], regime=p["regime"],
                            side=p["side"], initial_volume=p["initial_volume"],
                            mark_mae_r=p["adverse"], mark_mfe_r=p["peak"])
        return closed

    def _advance_book(self, state, event, policies, events, force=False):
        symbol = event["symbol"]
        account = state["account"]
        keep = []
        force = force or state["killed"] or account["daily_locked"]
        if force:
            # An emergency requested during a missing feed cannot execute at a
            # retrospectively observed candle open. Use the first fresh mark.
            event = dict(event, start_ms=event["time_ms"], open=event["close"], low=event["close"],
                         high=event["close"], force_reason=state["kill_reason"] or "DAILY_DD_LOCKOUT")
        for p in state["books"].get(symbol, []):
            closed = self._advance(p, event, policies, account, events, force or bool(event.get("last")))
            if p["account_role"]:
                settlement = p["net_money"] if closed else p["realized"]
                account["balance"] += settlement - p.get("settled", 0.)
                p["settled"] = settlement
                if closed:
                    account["losses"] = account["losses"] + 1 if p["net_money"] < 0 else 0
                    if account["losses"] >= self.config.risk.consecutive_loss_limit:
                        account["cooldown"] = event["time_ms"] // 1000 + self.config.risk.consecutive_loss_cooldown_min * 60
                    state["net_money"] += p["net_money"]
                    state["trades"] += 1
                    record_metrics(state["metrics"], net=p["net_money"], pnl_r=p["value_r"],
                                   initial_risk=p["initial_risk_money"], costs=p["total_cost_money"])
            if not closed:
                keep.append(p)
        state["books"][symbol] = keep

    def _mark(self, state, now, events):
        account = state["account"]
        equity, margin, risk = self._totals(state)
        account["equity"] = equity
        account["peak"] = max(account["peak"], equity)
        account["balance_peak"] = max(account["balance_peak"], account["balance"])
        dd = 100 * (account["peak"] - equity) / account["peak"]
        state["max_floating_dd_pct"] = max(state["max_floating_dd_pct"], dd)
        state["max_realized_dd_pct"] = max(state["max_realized_dd_pct"],
            100 * (account["balance_peak"] - account["balance"]) / account["balance_peak"])
        state["max_margin"] = max(state["max_margin"], margin)
        state["max_open_risk_pct"] = max(state["max_open_risk_pct"], 100 * risk / max(equity, 1e-9))
        state["max_concurrent_positions"] = max(state["max_concurrent_positions"], len(self._positions(state)))
        daily_dd = 100 * (account["day_start"] - equity) / max(account["day_start"], 1e-9)
        account["daily_locked"] |= daily_dd >= self.config.risk.max_daily_drawdown_pct
        if dd >= self.assumptions.max_drawdown_pct or equity <= margin or (
                self.assumptions.kill_at_ms is not None and now >= self.assumptions.kill_at_ms):
            state["killed"], state["kill_reason"] = True, "PORTFOLIO_KILL_SWITCH"
        if state["killed"] or account["daily_locked"]:
            state["pending"].clear()
        return dict(time_ms=now, balance=account["balance"], equity=equity, margin=margin,
                    free_margin=equity-margin, open_risk=risk, positions=len(self._positions(state)))

    def step(self, previous, index):
        state = deepcopy(previous)
        group = self.market.events[index]
        now = group["time_ms"]
        policies = ReplayPolicies(self.config, self.seed, state["policy"])
        shield, events = self._shields(state), []
        day = datetime.fromtimestamp(now / 1000, timezone.utc).date().isoformat()
        if state["account"]["day"] != day:
            state["account"].update(day=day, day_start=self._totals(state)[0], daily_locked=False)
        for event in group["closes"]:
            state["quotes"][event["symbol"]] = event
            self._advance_book(state, event, policies, events)
        for event in group["quotes"]:
            symbol = event["symbol"]
            state["quotes"][symbol] = event
            shield.record_spread(symbol, event["spread"] / self.specs[symbol].point)
            self._advance_book(state, event, policies, events)
        self._mark(state, now, events)
        if state["killed"] or state["account"]["daily_locked"]:
            for symbol in sorted(state["books"]):
                if state["books"][symbol] and state["quotes"][symbol]["time_ms"] == now:
                    quote = state["quotes"][symbol]
                    flat = dict(quote, time_ms=now, start_ms=now,
                                open=quote["close"], low=quote["close"], high=quote["close"],
                                force_reason=state["kill_reason"] or "DAILY_DD_LOCKOUT")
                    self._advance_book(state, flat, policies, events, force=True)
        for symbol, pending in list(state["pending"].items()):
            if now - pending["decision_ms"] > self.config.instruments.order_ttl_ms:
                del state["pending"][symbol]
                events.append(dict(kind="BLOCK", symbol=symbol, reason="ORDER_EXPIRED"))
        for event in group["scans"]:
            symbol = event["symbol"]
            bars, end = self.market.closed_bars(event)
            if bars and end != state["scanned"].get(symbol):
                state["scanned"][symbol] = end
                assessment = classify_regime(bars)
                if assessment:
                    shield.record_bar_for_shock(symbol, bars[-1], assessment.indicators.atr14, now // 1000)
                    if not any(p["symbol"] == symbol for p in self._positions(state)) and not event.get("last") and symbol not in state["pending"]:
                        self._scan(state, event, bars, assessment, policies, shield, events)
                        self._reserve(state, event, shield, policies, events)
        # Multiple ticks can share millisecond timestamps. Decisions fill only on
        # the final observed quote, never an earlier quote from the same batch.
        for event in {e["symbol"]: e for e in group["quotes"]}.values():
            pending = state["pending"].pop(event["symbol"], None)
            if pending:
                if event.get("last"):
                    events.append(dict(kind="BLOCK", symbol=event["symbol"], reason="DATA_END_CANCEL"))
                else:
                    self._open(state, pending, event, shield, policies, events)
        events.append(dict(kind="EQUITY", **self._mark(state, now, events)))
        state["spreads"] = {s: list(v) for s, v in shield._spread_history.items()}
        state["shocks"] = dict(shield._shock_until_ts)
        state["accounts"] = {}  # One persisted account, no aliased per-symbol copies.
        state["completed"] = index + 1 == len(self.market.events)
        for event in events:
            event.setdefault("time_ms", now)
        counts = Counter(state["counts"])
        counts.update(e["kind"] for e in events)
        state["counts"] = dict(counts)
        return state, events

    def report(self, state, cursor):
        report = super().report(state, cursor)
        equity, margin, risk = self._totals(state)
        report.update(balance=state["account"]["balance"], equity=equity, margin=margin,
            free_margin=equity-margin, open_risk=risk, killed=state["killed"],
            **{k: state[k] for k in ("max_floating_dd_pct", "max_realized_dd_pct", "max_margin",
                                     "max_concurrent_positions", "max_open_risk_pct")})
        return report
