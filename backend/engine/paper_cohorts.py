"""Incremental AI comparisons on independent virtual portfolios."""
import asyncio
import logging
from copy import deepcopy
from datetime import datetime, timezone

from backend.core.models import AccountState, DecisionEvent, DLPrediction, LivePosition, Side, utc_now_ms
from backend.engine.supervisor import build_context, price_drifted, scale_volume
from backend.evolution.meta_labeler import effective_ml_cutoff
from backend.features.dataset import extract_meta_features
from backend.features.htf import alignment, session_of
from backend.features.structure import structure_context
from backend.risk.manager import PortfolioRiskManager

COHORTS = {
    "raw": ("Paper No Veto", False, False, False, False, False),
    "ml": ("Paper + ML", True, False, False, False, False),
    "ml_dl": ("Paper + ML + DL", True, True, False, False, False),
    "ml_dl_rl1": ("Paper + ML + DL + RL1", True, True, True, False, False),
    "ml_dl_rl1_rl2": ("Paper + ML + DL + RL1 + RL2", True, True, True, True, False),
    "full": ("Paper + ML + DL + RL1 + RL2 + LLM", True, True, True, True, True),
}
PAPER_BOOKS = {name: f"PAPER-COMPARE-V1-{name.upper()}" for name in COHORTS}
PAPER_LABELS = {name: values[0] for name, values in COHORTS.items()}
PAPER_STATE_KEY = "paper_comparison_v1"


async def explain(orch, name, symbol, code, detail, *, status=None, emit=True):
    book = orch.paper_books[name]
    previous = book.decisions.get(symbol, {})
    book.status = status or detail
    book.decisions[symbol] = dict(code=code, detail=detail, timestamp_ms=utc_now_ms())
    if emit and previous.get("code") != code:
        await orch._log_decision(DecisionEvent(symbol=symbol,category="EXEC" if code=="OPEN" else "BLOCK",
            tag=PAPER_LABELS[name].upper(),message=f"{code}: {detail}",
            metadata={"book":name,"reason":code,"source":"PAPER"}))


def account_context(orch, name):
    book = orch.paper_books[name]
    floating = 0.
    positions = []
    for i, p in enumerate(book.positions.values()):
        tick = orch.ticks.get(p.symbol)
        price = (tick.bid if p.side == Side.BUY else tick.ask) if tick else p.entry_price
        floating += orch._paper_money(p, orch._paper_exit_px(p, price)) - orch.paper_costs(p.symbol)["commission_per_lot"] * p.volume
        positions.append(LivePosition(ticket=i+1,symbol=p.symbol,side=p.side,volume=p.volume,
            open_price=p.entry_price,current_price=price,sl=p.sl,tp=p.tp))
    return AccountState(balance=book.equity,equity=book.equity+floating,day_start_equity=book.day_start),positions


def authorize(orch, name, signal, spec, spread_pts):
    book = orch.paper_books[name]
    account, positions = account_context(orch, name)
    today = datetime.now(timezone.utc).date().isoformat()
    if book.day != today:
        book.day, book.day_start = today, account.equity
        account.day_start_equity = account.equity
    cfg = orch.config.risk.model_copy(update={"half_kelly_enabled": False})
    risk = PortfolioRiskManager(cfg)
    risk.killed, risk.paused = orch.risk.killed, orch.risk.paused
    risk.consecutive_losses, risk.cooldown_until_ts = book.losses, book.cooldown
    decision = risk.evaluate_entry(signal,account,positions,spec,spread_pts,.5,.25,int(utc_now_ms()//1000),
        commission_per_lot=orch.paper_costs(signal.symbol)["commission_per_lot"])
    loss = (abs(signal.entry_price-decision.adjusted_sl)/spec.tick_size*spec.tick_value
            + orch.paper_costs(signal.symbol)["commission_per_lot"]) * decision.volume
    if decision.approved and loss > account.equity * decision.risk_pct_used / 100 + 1e-8:
        decision.approved, decision.reason_code = False, "ACTUAL_RISK_BUDGET"
    return decision


async def scan_cohorts(orch, symbol, *, signals, bars, assess, spec, dl, spread_pts, htf, ichi, previous_day):
    tick = orch.ticks.get(symbol)
    if not orch.config.paper.enabled or tick is None:
        return
    if abs(utc_now_ms() - tick.timestamp_ms) > 15000:
        await explain(orch,"raw",symbol,"STALE_QUOTE","Waiting for fresh quote")
        return
    if not signals:
        for name, book in orch.paper_books.items():
            if symbol not in book.positions:
                await explain(orch,name,symbol,"NO_SETUP","No quantitative setup",emit=False)
        await orch._save_paper()
        return
    # All RL1 cohorts see the same pre-outcome frozen preference; lower cohorts
    # rank quantitative confidence without consuming bandit RNG or preferences.
    bandit_weights = None
    for name, (_, use_ml, use_dl, use_rl1, use_rl2, use_llm) in COHORTS.items():
        book = orch.paper_books[name]
        if symbol in book.positions:
            await explain(orch,name,symbol,"OPEN","Position already tracking",status="Tracking",emit=False)
            continue
        if symbol in book.positions or symbol in book.reviewing or book.scanned.get(symbol) == bars[-1].timestamp:
            continue
        book.scanned[symbol] = bars[-1].timestamp
        if use_ml and not orch.ml_labeler.trained:
            await explain(orch,name,symbol,"ML_UNAVAILABLE","Waiting for ML model")
            continue
        if use_dl and not orch.dl_net.trained:
            await explain(orch,name,symbol,"DL_UNAVAILABLE","Waiting for DL model")
            continue
        if use_rl2 and not orch.config.ai.rl_exit_enabled:
            await explain(orch,name,symbol,"RL2_DISABLED","RL2 disabled")
            continue
        if use_rl1 and bandit_weights is None:
            bandit_weights = deepcopy(orch.bandit).get_weights(symbol,assess.regime,explore=False)
        signal = max(signals,key=lambda s:s.confidence*(.5+bandit_weights.get(s.strategy_id,.25)) if use_rl1 else s.confidence)
        prediction = dl if use_dl else DLPrediction()
        feature_vector = extract_meta_features(signal,assess.indicators,spread_pts*spec.point,prediction,bars[-1].timestamp,
            htf=htf,server_offset_sec=orch.server_offset_sec,structure=structure_context(bars,ichi,previous_day))
        probability = orch.ml_labeler.predict_win_probability(feature_vector) if use_ml else .5
        features = feature_vector.tolist()
        sign = 1 if signal.side == Side.BUY else -1
        context = dict(htf_m15=alignment(sign,htf[0]),htf_h1=alignment(sign,htf[1]),
            session=session_of(bars[-1].timestamp,orch.server_offset_sec),ichi_m15=int(sign*ichi))
        rr = abs(signal.tp_price-signal.entry_price)/max(abs(signal.entry_price-signal.sl_price),spec.point)
        cutoff = effective_ml_cutoff(orch.config.ai.ml_min_probability,rr)
        if use_ml and probability < cutoff:
            await explain(orch,name,symbol,"ML_FILTER",f"P(win) {probability:.4f} < {cutoff:.4f}",status="ML rejected setup")
            continue
        # Each arm uses the same risk budget. ML changes admission and RL1 changes
        # strategy choice; neither silently gives an arm a larger risk allowance.
        dl_align = prediction.prob_up if signal.side == Side.BUY else prediction.prob_down
        if use_llm:
            if not orch.supervisor.active:
                await explain(orch,name,symbol,"LLM_UNAVAILABLE","Waiting for LLM supervisor")
                continue
            book.reviewing.add(symbol)
            await explain(orch,name,symbol,"LLM_REVIEW","Waiting for LLM review",status="Waiting for LLM review")
            task = asyncio.create_task(review_cohort(orch,name,signal,assess,spec,probability,dl_align,spread_pts,context,features,bars,dl))
            orch._cohort_tasks.add(task)
            task.add_done_callback(orch._cohort_tasks.discard)
        else:
            await fill_cohort(orch,name,signal,assess,spec,probability,dl_align,context,features)
    await orch._save_paper()


async def fill_cohort(orch,name,signal,assess,spec,probability,dl_align,context,features,multiplier=1.):
    book = orch.paper_books[name]
    tick = orch.ticks.get(signal.symbol)
    if tick is None or abs(utc_now_ms()-tick.timestamp_ms) > 15000:
        await explain(orch,name,signal.symbol,"STALE_QUOTE","Waiting for fresh quote")
        return
    if any(p.symbol not in orch.ticks or abs(utc_now_ms()-orch.ticks[p.symbol].timestamp_ms) > 15000
           for p in book.positions.values()):
        await explain(orch,name,signal.symbol,"STALE_PORTFOLIO_QUOTE","Stale portfolio quote")
        return
    verdict = orch.shields.evaluate(signal.symbol,tick.spread_points)
    if not verdict.allowed:
        await explain(orch,name,signal.symbol,verdict.reason_code,verdict.detail,status=verdict.reason_code)
        return
    slip = orch.paper_costs(signal.symbol)["slippage_points"]*spec.point
    entry = round(tick.ask+slip if signal.side == Side.BUY else tick.bid-slip,spec.digits)
    signal = signal.model_copy(update={"entry_price":entry})
    decision = authorize(orch,name,signal,spec,tick.spread_points)
    if not decision.approved:
        await explain(orch,name,signal.symbol,decision.reason_code,decision.detail,status=decision.reason_code)
        return
    if multiplier < 1:
        decision.volume = scale_volume(decision.volume,multiplier,spec)
    if decision.volume <= 0:
        await explain(orch,name,signal.symbol,"MINIMUM_LOT","Reduced below minimum lot")
        return
    await orch._open_paper_position(signal.symbol,signal,decision,assess,spec,probability,dl_align,
        tick.spread_points,books=(name,),context=context,entry_features=features)
    await explain(orch,name,signal.symbol,"OPEN",f"{signal.side.value} {decision.volume} lot @ {entry}",status="Tracking")


async def review_cohort(orch,name,signal,assess,spec,probability,dl_align,spread_pts,context,features,bars,dl):
    book = orch.paper_books[name]
    generation = orch.paper_generation
    try:
        account,positions = account_context(orch,name)
        if orch.supervisor.uses_per_trade_review(signal.strategy_id):
            decision = authorize(orch,name,signal,spec,spread_pts)
            if not decision.approved:
                await explain(orch,name,signal.symbol,decision.reason_code,decision.detail,status=decision.reason_code)
                return
            ctx = build_context(signal=signal,spec=spec,volume=decision.volume,sl=decision.adjusted_sl,tp=decision.adjusted_tp,
                spread_points=spread_pts,bars=bars,ind=assess.indicators,dl_up=dl.prob_up,dl_down=dl.prob_down,
                ml_prob=probability,bandit_weight=.25,open_positions=positions,recent_trades=[],
                daily_dd_pct=account.daily_dd_pct,max_daily_dd_pct=orch.config.risk.max_daily_drawdown_pct,
                consecutive_losses=book.losses,hour_utc=datetime.now(timezone.utc).hour)
            verdict = await orch.supervisor.review(ctx)
        else:
            if orch.supervisor.brief_is_due():
                await orch.refresh_supervisor_brief()
            verdict = orch.supervisor.evaluate_from_brief(signal.symbol,signal.side,signal.strategy_id)
        if generation != orch.paper_generation:
            return
        if verdict.error or not verdict.allows_entry:
            await explain(orch,name,signal.symbol,"LLM_UNAVAILABLE" if verdict.error else "LLM_FILTER",
                "LLM unavailable" if verdict.error else "LLM rejected setup")
            return
        tick = orch.ticks.get(signal.symbol)
        px = tick.ask if tick and signal.side == Side.BUY else tick.bid if tick else signal.entry_price
        if price_drifted(signal.side,signal.entry_price,px,signal.atr,orch.config.supervisor.max_price_drift_atr):
            await explain(orch,name,signal.symbol,"PRICE_DRIFT","Price drift during review")
            return
        await fill_cohort(orch,name,signal,assess,spec,probability,dl_align,context,features,min(1.,max(0.,verdict.size_multiplier)))
    except Exception:
        await explain(orch,name,signal.symbol,"LLM_ERROR","LLM review failed")
        logging.getLogger(__name__).exception("Paper cohort review failed")
    finally:
        book.reviewing.discard(signal.symbol)
        await orch._save_paper()
