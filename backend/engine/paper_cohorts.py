"""Two exclusive paper modes using the original RL1 -> ML(with DL) entry pipeline."""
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
    "full": ("Full Entry", True, True, True, True, False),
    "veto": ("Full Entry + LLM", True, True, True, True, True),
}
PAPER_BOOKS={name:f"PAPER-FULL-V2-{name.upper()}" for name in COHORTS}
PAPER_LABELS={name:values[0] for name,values in COHORTS.items()}
PAPER_STATE_KEY="paper_full_v2"
LEGACY_LLM_VERSION="PAPER-EXCLUSIVE-V1-FULL"


def paper_category(version):
    return next((name for name,value in PAPER_BOOKS.items() if value==version),None)


def paper_versions(name):
    return [PAPER_BOOKS[name]]


def evaluate_full_entry(orch,symbol,signals,bars,assess,spec,dl,spread_pts,htf,ichi,previous_day,explore=False):
    candidates=[dict(strategy=s.strategy_id,side=s.side.value,confidence=s.confidence) for s in signals]
    allowed=[s for s in signals if orch.governor.allow_main_entry(s.strategy_id)[0]]
    gov_block=None
    if signals and not allowed:
        _,code,detail=orch.governor.allow_main_entry(signals[0].strategy_id)
        gov_block=(code,detail,signals[0])
    if not allowed:
        return dict(signal=None,features=None,probability=None,cutoff=None,weight=0.,dl=dl,candidates=candidates,governor_block=gov_block)
    bandit=orch.bandit if explore else deepcopy(orch.bandit)
    weights=bandit.get_weights(symbol,assess.regime,explore=explore)
    signal=max(allowed,key=lambda s:s.confidence*(.5+weights.get(s.strategy_id,.25)))
    features=extract_meta_features(signal,assess.indicators,spread_pts*spec.point,dl,bars[-1].timestamp,
        htf=htf,server_offset_sec=orch.server_offset_sec,structure=structure_context(bars,ichi,previous_day))
    probability=orch.ml_labeler.predict_win_probability(features) if orch.ml_labeler.trained else None
    rr=abs(signal.tp_price-signal.entry_price)/max(abs(signal.entry_price-signal.sl_price),spec.point)
    return dict(signal=signal,features=features,probability=probability,cutoff=effective_ml_cutoff(orch.config.ai.ml_min_probability,rr),
        weight=weights.get(signal.strategy_id,.25),dl=dl,candidates=candidates,governor_block=None)


def paper_balance(orch):
    start=orch.config.paper.start_equity
    return start+sum(book.equity-start for book in orch.paper_books.values())


def account_context(orch,name):
    floating,positions=0.,[]
    for book in orch.paper_books.values():
        for p in book.positions.values():
            tick=orch.ticks.get(p.symbol)
            price=(tick.bid if p.side==Side.BUY else tick.ask) if tick else p.entry_price
            floating+=orch._paper_money(p,orch._paper_exit_px(p,price))-orch.paper_costs(p.symbol)["commission_per_lot"]*p.volume
            positions.append(LivePosition(ticket=len(positions)+1,symbol=p.symbol,side=p.side,volume=p.volume,
                open_price=p.entry_price,current_price=price,sl=p.sl,tp=p.tp))
    balance=paper_balance(orch)
    return AccountState(balance=balance,equity=balance+floating,day_start_equity=orch.paper_books["full"].day_start),positions


def authorize(orch,name,signal,spec,spread_pts,context=None,*,ml_probability=.5,bandit_weight=.25):
    ledger=orch.paper_books["full"]
    account,positions=account_context(orch,name)
    today=datetime.now(timezone.utc).date().isoformat()
    if ledger.day!=today:
        ledger.day,ledger.day_start=today,account.equity
        account.day_start_equity=account.equity
        for bname,b in orch.paper_books.items():
            if bname=="full":
                continue
            b_float=0.0
            for p in b.positions.values():
                tk=orch.ticks.get(p.symbol)
                px=(tk.bid if p.side==Side.BUY else tk.ask) if tk else p.entry_price
                b_float+=orch._paper_money(p,orch._paper_exit_px(p,px))-orch.paper_costs(p.symbol)["commission_per_lot"]*p.volume
            b.day,b.day_start=today,round(b.equity+b_float,2)
    risk=PortfolioRiskManager(orch.config.risk)
    risk.killed,risk.paused=orch.risk.killed,orch.risk.paused
    risk.consecutive_losses,risk.cooldown_until_ts=ledger.losses,ledger.cooldown
    decision=risk.evaluate_entry(signal,account,positions,spec,spread_pts,ml_probability,bandit_weight,utc_now_ms()//1000,
        commission_per_lot=orch.paper_costs(signal.symbol)["commission_per_lot"])
    loss=(abs(signal.entry_price-decision.adjusted_sl)/spec.tick_size*spec.tick_value+orch.paper_costs(signal.symbol)["commission_per_lot"])*decision.volume
    max_budget_pct = max(decision.risk_pct_used, orch.config.risk.max_risk_pct) if decision.volume <= spec.volume_min + 1e-9 else decision.risk_pct_used
    if decision.approved and loss>account.equity*max_budget_pct/100+1e-8:
        decision.approved,decision.reason_code=False,"ACTUAL_RISK_BUDGET"
    if decision.approved and context is not None:
        block=orch._entry_filter(context,strategy_id=signal.strategy_id,regime=signal.regime.value)
        if block.code:
            decision.approved,decision.reason_code,decision.detail=False,block.code,block.detail
    if decision.approved:
        gov_ok,gov_code,gov_detail=orch.governor.allow_main_entry(signal.strategy_id)
        if not gov_ok:
            if gov_code=="GOVERNOR_SHADOW_ONLY":
                orch.governor.track_shadow_signal(
                    signal,signal.entry_price,utc_now_ms()//1000,max_hold_min=orch.config.paper.max_hold_min
                )
            decision.approved,decision.reason_code,decision.detail=False,gov_code,gov_detail
        else:
            gov_mult=orch.governor.risk_multiplier(signal.strategy_id)
            if gov_mult<0.999:
                scaled=scale_volume(decision.volume,gov_mult,spec)
                if scaled>0:
                    decision.volume=scaled
    return decision


async def explain(orch,name,symbol,code,detail,*,status=None,emit=True):
    book=orch.paper_books[name]
    previous=book.decisions.get(symbol,{})
    opportunity=orch.paper_books["full"].scanned.get(symbol)
    component=next((p for p in ("ML","DL","RL1","RL2","LLM") if code.startswith(p)),"EXECUTION" if code=="OPEN" else "RISK")
    book.status=status or detail
    book.decisions[symbol]=dict(code=code,detail=detail,component=component,opportunity=opportunity,timestamp_ms=utc_now_ms())
    if emit and (previous.get("code")!=code or previous.get("opportunity")!=opportunity):
        await orch._log_decision(DecisionEvent(symbol=symbol,category="EXEC" if code=="OPEN" else "BLOCK",
            tag=f"{component} {code}",message=f"{PAPER_LABELS[name]}: {detail}",
            metadata={"book":name,"reason":code,"component":component,"source":"PAPER"}))


async def scan_cohorts(orch,symbol,*,signals,bars,assess,spec,dl,spread_pts,htf,ichi,previous_day):
    ledger=orch.paper_books["full"]
    tick=orch.ticks.get(symbol)
    if not orch.config.paper.enabled or tick is None:return
    if orch.config.instruments.entry_symbols is not None and symbol not in orch.config.instruments.entry_symbols:return
    if any(symbol in b.positions or symbol in b.reviewing for b in orch.paper_books.values()):return
    if ledger.scanned.get(symbol)==bars[-1].timestamp:return
    if abs(utc_now_ms()-tick.timestamp_ms)>15000:return
    ledger.scanned[symbol]=bars[-1].timestamp
    if signals:
        orch._track_governor_shadows(signals,bars[-1].timestamp,spread_pts,spec)
    entry=evaluate_full_entry(orch,symbol,signals,bars,assess,spec,dl,spread_pts,htf,ichi,previous_day,explore=True)
    frame=await orch.start_signal_diagnostic(symbol,bars[-1].timestamp,entry,"PAPER")
    signal=entry["signal"]
    if signal is None:
        if entry.get("governor_block"):
            code,detail,_=entry["governor_block"]
            await orch.signal_stage(frame,"RISK","REJECT",f"{code}: {detail}")
            await explain(orch,"full",symbol,code,detail)
        await orch._save_paper()
        return
    probability=entry["probability"] if orch.ml_labeler.trained else .5
    if not orch.ml_labeler.trained:
        await orch.signal_stage(frame,"ML","BYPASS","No trained champion; deterministic entry collects learning outcomes")
    if orch.ml_labeler.trained and probability<entry["cutoff"]:
        await orch.signal_stage(frame,"ML","REJECT",f"P(win) {probability:.4f} < cutoff {entry['cutoff']:.4f}")
        await explain(orch,"full",symbol,"ML_FILTER",f"P(win) {probability:.4f} < {entry['cutoff']:.4f}")
        await orch._save_paper()
        return
    if orch.ml_labeler.trained:
        await orch.signal_stage(frame,"ML","PASS",f"P(win) {probability:.4f} >= cutoff {entry['cutoff']:.4f}; DL included as input")
    sign=1 if signal.side==Side.BUY else -1
    context=dict(htf_m15=alignment(sign,htf[0]),htf_h1=alignment(sign,htf[1]),session=session_of(bars[-1].timestamp,orch.server_offset_sec),
        ichi_m15=int(sign*ichi),diagnostic_id=frame["id"])
    dl_align=dl.prob_up if signal.side==Side.BUY else dl.prob_down
    bandit_weight=entry["weight"]
    if orch.supervisor.active:
        ledger.reviewing.add(symbol)
        await orch.signal_stage(frame,"LLM","PENDING","Final veto review")
        task=asyncio.create_task(review_cohort(orch,signal,assess,spec,probability,dl_align,spread_pts,context,entry["features"].tolist(),bars,dl,frame,bandit_weight=bandit_weight))
        orch._cohort_tasks.add(task)
        task.add_done_callback(orch._cohort_tasks.discard)
    else:
        await orch.signal_stage(frame,"LLM","DISABLED","Full Entry without LLM veto")
        await fill_cohort(orch,"full",signal,assess,spec,probability,dl_align,context,entry["features"].tolist(),frame=frame,bandit_weight=bandit_weight)
    await orch._save_paper()


async def fill_cohort(orch,name,signal,assess,spec,probability,dl_align,context,features,multiplier=1.,veto="",frame=None,*,bandit_weight=.25):
    if any(signal.symbol in b.positions for b in orch.paper_books.values()):return False
    tick=orch.ticks.get(signal.symbol)
    if tick is None or abs(utc_now_ms()-tick.timestamp_ms)>15000:
        if frame:await orch.signal_stage(frame,"RISK","REJECT","Stale market quote")
        return False
    if any(p.symbol not in orch.ticks or abs(utc_now_ms()-orch.ticks[p.symbol].timestamp_ms)>15000 for b in orch.paper_books.values() for p in b.positions.values()):
        if frame:await orch.signal_stage(frame,"RISK","REJECT","Stale portfolio quote")
        return False
    shield=orch.shields.evaluate(signal.symbol,tick.spread_points)
    if not shield.allowed:
        if frame:await orch.signal_stage(frame,"RISK","REJECT",shield.detail)
        return False
    slip=orch.paper_costs(signal.symbol)["slippage_points"]*spec.point
    entry=round(tick.ask+slip if signal.side==Side.BUY else tick.bid-slip,spec.digits)
    signal=signal.model_copy(update={"entry_price":entry})
    decision=authorize(orch,name,signal,spec,tick.spread_points,context,ml_probability=probability,bandit_weight=bandit_weight)
    if not decision.approved:
        await explain(orch,name,signal.symbol,decision.reason_code,decision.detail)
        if frame:await orch.signal_stage(frame,"RISK","REJECT",f"{decision.reason_code}: {decision.detail}")
        return False
    if multiplier<1:decision.volume=scale_volume(decision.volume,multiplier,spec)
    if decision.volume<=0:
        if frame:await orch.signal_stage(frame,"RISK","REJECT","Reduced below minimum lot")
        return False
    if frame:await orch.signal_stage(frame,"RISK","PASS",decision.detail)
    await orch._open_paper_position(signal.symbol,signal,decision,assess,spec,probability,dl_align,tick.spread_points,
        books=(name,),context=context,entry_features=features,veto=veto)
    await explain(orch,name,signal.symbol,"OPEN",f"{signal.side.value} {decision.volume} lot @ {entry}")
    if frame:await orch.signal_stage(frame,"ENTRY","OPEN",f"{PAPER_LABELS[name]}: {signal.side.value} {decision.volume} lot @ {entry}")
    return True


async def review_cohort(orch,signal,assess,spec,probability,dl_align,spread_pts,context,features,bars,dl,frame,*,bandit_weight=.25):
    ledger=orch.paper_books["full"]
    generation=orch.paper_generation
    try:
        account,positions=account_context(orch,"veto")
        risk=authorize(orch,"veto",signal,spec,spread_pts,context,ml_probability=probability,bandit_weight=bandit_weight)
        if not risk.approved:
            await orch.signal_stage(frame,"RISK","REJECT",risk.detail)
            return
        await orch.signal_stage(frame,"RISK","PASS",risk.detail)
        if orch.supervisor.uses_per_trade_review(signal.strategy_id):
            ctx=build_context(signal=signal,spec=spec,volume=risk.volume,sl=risk.adjusted_sl,tp=risk.adjusted_tp,
                spread_points=spread_pts,bars=bars,ind=assess.indicators,dl_up=dl.prob_up,dl_down=dl.prob_down,
                ml_prob=probability,bandit_weight=bandit_weight,open_positions=positions,recent_trades=[],daily_dd_pct=account.daily_dd_pct,
                max_daily_dd_pct=orch.config.risk.max_daily_drawdown_pct,consecutive_losses=ledger.losses,hour_utc=datetime.now(timezone.utc).hour)
            verdict=await orch.supervisor.review(ctx)
        else:
            if orch.supervisor.brief_is_due():await orch.refresh_supervisor_brief()
            verdict=orch.supervisor.evaluate_from_brief(signal.symbol,signal.side,signal.strategy_id)
        if generation!=orch.paper_generation:return
        if verdict.error or not verdict.allows_entry:
            await orch.signal_stage(frame,"LLM","ERROR" if verdict.error else "REJECT",f"LLM unavailable: {verdict.error}" if verdict.error else f"LLM vetoed; virtual Full Entry only. {getattr(verdict, 'reason', '')}")
            await fill_cohort(orch,"full",signal,assess,spec,probability,dl_align,context,features,veto="NONE" if verdict.error else "REJECT",frame=frame,bandit_weight=bandit_weight)
            return
        tick=orch.ticks.get(signal.symbol)
        px=tick.ask if tick and signal.side==Side.BUY else tick.bid if tick else signal.entry_price
        if price_drifted(signal.side,signal.entry_price,px,signal.atr,orch.config.supervisor.max_price_drift_atr):
            await orch.signal_stage(frame,"RISK","REJECT","Price drift during final LLM review")
            return
        await orch.signal_stage(frame,"LLM","PASS","APPROVE" if verdict.size_multiplier>=1 else "REDUCE")
        await fill_cohort(orch,"veto",signal,assess,spec,probability,dl_align,context,features,
            min(1.,max(0.,verdict.size_multiplier)),veto="APPROVE" if verdict.size_multiplier>=1 else "REDUCE",frame=frame,bandit_weight=bandit_weight)
    except Exception:
        logging.getLogger(__name__).exception("Paper final LLM veto failed")
        if generation==orch.paper_generation:
            await orch.signal_stage(frame,"LLM","ERROR","LLM review failed; virtual Full Entry only")
            await fill_cohort(orch,"full",signal,assess,spec,probability,dl_align,context,features,frame=frame,bandit_weight=bandit_weight)
    finally:
        ledger.reviewing.discard(signal.symbol)
        await orch._save_paper()
