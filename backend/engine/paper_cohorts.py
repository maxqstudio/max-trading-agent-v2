"""Exclusive paper categories: one setup is routed to its highest completed AND stage."""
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
    "raw": ("RAW ONLY", False, False, False, False, False),
    "ml": ("RAW + ML ONLY", True, False, False, False, False),
    "ml_dl": ("RAW + ML + DL ONLY", True, True, False, False, False),
    "ml_dl_rl1": ("RAW + ML + DL + RL1 ONLY", True, True, True, False, False),
    "ml_dl_rl1_rl2": ("RAW + ML + DL + RL1 + RL2 ONLY", True, True, True, True, False),
    "full": ("ALL AI", True, True, True, True, True),
}
PAPER_BOOKS = {name: f"PAPER-EXCLUSIVE-V1-{name.upper()}" for name in COHORTS}
PAPER_LABELS = {name: values[0] for name, values in COHORTS.items()}
PAPER_STATE_KEY = "paper_exclusive_v1"


async def explain(orch, name, symbol, code, detail, *, status=None, emit=True):
    book = orch.paper_books[name]
    previous = book.decisions.get(symbol, {})
    opportunity = orch.paper_books["raw"].scanned.get(symbol)
    book.status = status or detail
    component = next((prefix for prefix in ("ML","DL","RL1","RL2","LLM") if code.startswith(prefix)),
                     "EXECUTION" if code in ("OPEN","PRICE_DRIFT") else "QUANT" if code=="NO_SETUP" else "RISK")
    book.decisions[symbol] = dict(code=code, detail=detail, component=component, opportunity=opportunity, timestamp_ms=utc_now_ms())
    if emit and (previous.get("code") != code or previous.get("opportunity") != opportunity):
        await orch._log_decision(DecisionEvent(symbol=symbol,category="EXEC" if code=="OPEN" else "BLOCK",
            tag=f"{component} {'VETO' if code.endswith('FILTER') else code}",message=f"{PAPER_LABELS[name]}: {detail}",
            metadata={"book":name,"reason":code,"component":component,"source":"PAPER","scope":"agent"}))


def paper_balance(orch):
    start = orch.config.paper.start_equity
    return start + sum(book.equity-start for book in orch.paper_books.values())


def account_context(orch, name):
    floating, positions = 0., []
    for book in orch.paper_books.values():
        for p in book.positions.values():
            tick = orch.ticks.get(p.symbol)
            price = (tick.bid if p.side == Side.BUY else tick.ask) if tick else p.entry_price
            floating += orch._paper_money(p,orch._paper_exit_px(p,price))-orch.paper_costs(p.symbol)["commission_per_lot"]*p.volume
            positions.append(LivePosition(ticket=len(positions)+1,symbol=p.symbol,side=p.side,volume=p.volume,
                open_price=p.entry_price,current_price=price,sl=p.sl,tp=p.tp))
    balance = paper_balance(orch)
    return AccountState(balance=balance,equity=balance+floating,day_start_equity=orch.paper_books["raw"].day_start),positions


def authorize(orch, name, signal, spec, spread_pts):
    book = orch.paper_books["raw"]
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


def dl_allows(signal, prediction):
    aligned = prediction.prob_up if signal.side == Side.BUY else prediction.prob_down
    opposing = prediction.prob_down if signal.side == Side.BUY else prediction.prob_up
    return aligned > max(opposing,prediction.prob_flat)


def features_for(orch, signal, bars, assess, spec, spread_pts, htf, ichi, previous_day):
    # ML makes its own decision without a DL input; DL is a separate AND gate.
    return extract_meta_features(signal,assess.indicators,spread_pts*spec.point,DLPrediction(),bars[-1].timestamp,
        htf=htf,server_offset_sec=orch.server_offset_sec,structure=structure_context(bars,ichi,previous_day))


def ml_allows(orch, signal, features, spec):
    probability = orch.ml_labeler.predict_win_probability(features)
    rr = abs(signal.tp_price-signal.entry_price)/max(abs(signal.entry_price-signal.sl_price),spec.point)
    cutoff = effective_ml_cutoff(orch.config.ai.ml_min_probability,rr)
    return probability >= cutoff, probability, cutoff


async def scan_cohorts(orch, symbol, *, signals, bars, assess, spec, dl, spread_pts, htf, ichi, previous_day):
    tick = orch.ticks.get(symbol)
    ledger = orch.paper_books["raw"]
    if not orch.config.paper.enabled or tick is None:
        return
    if any(symbol in b.positions or symbol in b.reviewing for b in orch.paper_books.values()):
        return
    if ledger.scanned.get(symbol)==bars[-1].timestamp:
        return
    if abs(utc_now_ms()-tick.timestamp_ms)>15000:
        await explain(orch,"raw",symbol,"STALE_QUOTE","Waiting for fresh quote")
        return
    ledger.scanned[symbol]=bars[-1].timestamp
    if not signals:
        await explain(orch,"raw",symbol,"NO_SETUP","No quantitative setup",emit=False)
        await orch._save_paper()
        return
    signal = max(signals,key=lambda item:item.confidence)
    features = features_for(orch,signal,bars,assess,spec,spread_pts,htf,ichi,previous_day)
    category, probability, dl_align = "raw", .5, DLPrediction().prob_up
    if not orch.ml_labeler.trained:
        await explain(orch,"ml",symbol,"ML_UNAVAILABLE","Waiting for ML model")
    else:
        passed,probability,cutoff = ml_allows(orch,signal,features,spec)
        if not passed:
            await explain(orch,"ml",symbol,"ML_FILTER",f"P(win) {probability:.4f} < {cutoff:.4f}",status="ML rejected setup")
            probability=.5
        else:
            category="ml"
            await explain(orch,"ml",symbol,"ML_PASS",f"P(win) {probability:.4f} >= {cutoff:.4f}")
            if not orch.dl_net.trained:
                await explain(orch,"ml_dl",symbol,"DL_UNAVAILABLE","Waiting for DL model")
            elif not dl_allows(signal,dl):
                await explain(orch,"ml_dl",symbol,"DL_FILTER",f"Direction disagrees: up={dl.prob_up:.4f}, down={dl.prob_down:.4f}, flat={dl.prob_flat:.4f}")
            else:
                category="ml_dl"
                dl_align=dl.prob_up if signal.side==Side.BUY else dl.prob_down
                await explain(orch,"ml_dl",symbol,"DL_PASS",f"Direction supports {signal.side.value}")
                weights=deepcopy(orch.bandit).get_weights(symbol,assess.regime,explore=False)
                chosen=max(signals,key=lambda item:item.confidence*(.5+weights.get(item.strategy_id,.25)))
                chosen_features=features_for(orch,chosen,bars,assess,spec,spread_pts,htf,ichi,previous_day)
                chosen_ok,chosen_probability,_=ml_allows(orch,chosen,chosen_features,spec)
                if not chosen_ok or not dl_allows(chosen,dl):
                    await explain(orch,"ml_dl_rl1",symbol,"RL1_FILTER","RL1 selected strategy does not pass both prior ML and DL gates")
                else:
                    category="ml_dl_rl1"
                    signal,features,probability=chosen,chosen_features,chosen_probability
                    dl_align=dl.prob_up if signal.side==Side.BUY else dl.prob_down
                    await explain(orch,category,symbol,"RL1_SELECTED",signal.strategy_id)
                    if orch.config.ai.rl_exit_enabled:
                        category="ml_dl_rl1_rl2"
                        await explain(orch,category,symbol,"RL2_READY","Q-learning exit management enabled (not an entry vote)")
                    else:
                        await explain(orch,"ml_dl_rl1_rl2",symbol,"RL2_DISABLED","RL2 disabled")
    sign=1 if signal.side==Side.BUY else -1
    context=dict(htf_m15=alignment(sign,htf[0]),htf_h1=alignment(sign,htf[1]),
        session=session_of(bars[-1].timestamp,orch.server_offset_sec),ichi_m15=int(sign*ichi))
    if category=="ml_dl_rl1_rl2" and orch.supervisor.active:
        ledger.reviewing.add(symbol)
        await explain(orch,"full",symbol,"LLM_REVIEW","Waiting for LLM review")
        task=asyncio.create_task(review_cohort(orch,"full",signal,assess,spec,probability,dl_align,
            spread_pts,context,features.tolist(),bars,dl))
        orch._cohort_tasks.add(task)
        task.add_done_callback(orch._cohort_tasks.discard)
    else:
        if category=="ml_dl_rl1_rl2":
            await explain(orch,"full",symbol,"LLM_UNAVAILABLE","LLM disabled; category stops at RL2")
        await fill_cohort(orch,category,signal,assess,spec,probability,dl_align,context,features.tolist())
    await orch._save_paper()


async def fill_cohort(orch,name,signal,assess,spec,probability,dl_align,context,features,multiplier=1.,veto=""):
    book = orch.paper_books[name]
    if any(signal.symbol in item.positions for item in orch.paper_books.values()):
        return
    tick = orch.ticks.get(signal.symbol)
    if tick is None or abs(utc_now_ms()-tick.timestamp_ms) > 15000:
        await explain(orch,name,signal.symbol,"STALE_QUOTE","Waiting for fresh quote")
        return
    if any(p.symbol not in orch.ticks or abs(utc_now_ms()-orch.ticks[p.symbol].timestamp_ms) > 15000
           for item in orch.paper_books.values() for p in item.positions.values()):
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
        tick.spread_points,books=(name,),context=context,entry_features=features,veto=veto)
    await explain(orch,name,signal.symbol,"OPEN",f"{signal.side.value} {decision.volume} lot @ {entry}",status="Tracking")


async def review_cohort(orch,name,signal,assess,spec,probability,dl_align,spread_pts,context,features,bars,dl):
    book = orch.paper_books[name]
    entry_ledger = orch.paper_books["raw"]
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
                consecutive_losses=entry_ledger.losses,hour_utc=datetime.now(timezone.utc).hour)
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
            await fill_cohort(orch,"ml_dl_rl1_rl2",signal,assess,spec,probability,dl_align,context,features,
                              veto="NONE" if verdict.error else "REJECT")
            return
        tick = orch.ticks.get(signal.symbol)
        px = tick.ask if tick and signal.side == Side.BUY else tick.bid if tick else signal.entry_price
        if price_drifted(signal.side,signal.entry_price,px,signal.atr,orch.config.supervisor.max_price_drift_atr):
            await explain(orch,name,signal.symbol,"PRICE_DRIFT","Price drift during review")
            return
        await fill_cohort(orch,name,signal,assess,spec,probability,dl_align,context,features,
                          min(1.,max(0.,verdict.size_multiplier)),veto="REDUCE" if verdict.size_multiplier<1 else "APPROVE")
    except Exception:
        await explain(orch,name,signal.symbol,"LLM_ERROR","LLM review failed")
        if generation==orch.paper_generation:
            await fill_cohort(orch,"ml_dl_rl1_rl2",signal,assess,spec,probability,dl_align,context,features)
        logging.getLogger(__name__).exception("Paper cohort review failed")
    finally:
        entry_ledger.reviewing.discard(signal.symbol)
        await orch._save_paper()
