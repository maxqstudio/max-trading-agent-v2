import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from backend.core.models import utc_now_ms
from backend.features.dataset import META_FEATURE_NAMES
from test_paper_cohorts import setup,scan

@pytest.mark.asyncio
async def test_empty_champions_allow_deterministic_entry_and_supply_ml_outcome(tmp_path,monkeypatch):
    o,db=setup(tmp_path)
    o.ml_labeler.trained=False
    o.dl_net.trained=False
    await db.connect()
    try:
        await scan(o,monkeypatch)
        assert len(o.paper_snapshot()['positions'])==1
        assert o.signal_diagnostics[0]['stages']['ML']['status']=='BYPASS'
        assert o.signal_diagnostics[0]['stages']['DL']['status']=='WARMUP'
        tick=o.ticks['XAUUSD'].model_copy(update={'bid':2640.,'ask':2640.1})
        await o._update_paper_positions_on_tick(tick,utc_now_ms()//1000)
        x,y,w=await o.experiences.training_samples(train_cut=utc_now_ms()//1000+1,symbols={'XAUUSD'})
        assert x.shape==(1,len(META_FEATURE_NAMES))
        assert y.tolist()==[0]
    finally: await db.close()

@pytest.mark.asyncio
async def test_llm_veto_is_visible_in_execution_stream(tmp_path,monkeypatch):
    o,db=setup(tmp_path)
    o.supervisor=SimpleNamespace(active=True,uses_per_trade_review=lambda _:True,
        review=AsyncMock(return_value=SimpleNamespace(error='',allows_entry=False,size_multiplier=0.)))
    await db.connect()
    try:
        await scan(o,monkeypatch)
        await asyncio.gather(*o._cohort_tasks)
        assert any(e.tag=='LLM REJECT' and e.category=='BLOCK' for e in o.recent_decisions)
        assert o.paper_snapshot()['positions'][0]['book']=='full'
    finally:await db.close()

@pytest.mark.asyncio
async def test_gold_focus_skips_other_market_entries_and_datasets(tmp_path,monkeypatch):
    from backend.core.models import Bar
    o,db=setup(tmp_path)
    o.config.instruments.entry_symbols=['XAUUSD']
    await db.connect()
    try:
        await o._evaluate_symbol_on_bar_close(Bar(symbol='EURUSD',timestamp=1,open=1.,high=1.,low=1.,close=1.),1)
        assert not o.signal_diagnostics
        assert {r['symbol'] for r in o.get_live_state_snapshot()['radar']}=={'XAUUSD'}
        gold=Bar(symbol='XAUUSD',timestamp=1,open=1.,high=1.,low=1.,close=1.)
        await db.save_bars([gold.model_copy(update={'timestamp':i*60}) for i in range(120)])
        await db.save_bars([gold.model_copy(update={'symbol':'EURUSD','timestamp':i*60}) for i in range(120)])
        assert set(await o._training_bars())=={'XAUUSD'}
    finally:await db.close()

@pytest.mark.asyncio
async def test_training_ground_coverage_only_shows_gold_and_keeps_stored_forex(tmp_path):
    from backend.core.models import Bar
    o,db=setup(tmp_path)
    o.config.instruments.entry_symbols=['XAUUSD']
    await db.connect()
    try:
        gold=Bar(symbol='XAUUSD',timestamp=60,open=1.,high=1.,low=1.,close=1.)
        await db.save_bars([gold,gold.model_copy(update={'symbol':'EURUSD'})])
        status=await o.get_research_status()
        assert [(r['symbol'],r['bars']) for r in status['coverage']]==[('XAUUSD',1)]
        assert len(await db.load_recent_bars('EURUSD','M1'))==1
        o.config.instruments.entry_symbols=None
        assert {r['symbol'] for r in (await o.get_research_status())['coverage']}==set(o.config.instruments.symbols)
    finally:await db.close()

@pytest.mark.asyncio
async def test_gold_coverage_placeholder_when_only_forex_is_stored(tmp_path):
    from backend.core.models import Bar
    o,db=setup(tmp_path)
    o.config.instruments.entry_symbols=['XAUUSD']
    await db.connect()
    try:
        await db.save_bars([Bar(symbol='EURUSD',timestamp=60,open=1.,high=1.,low=1.,close=1.)])
        assert [(r['symbol'],r['bars']) for r in (await o.get_research_status())['coverage']]==[('XAUUSD',0)]
    finally:await db.close()

@pytest.mark.asyncio
async def test_old_multi_market_audit_not_presented_as_gold_only_result(tmp_path):
    o,db=setup(tmp_path)
    o.config.instruments.entry_symbols=['XAUUSD']
    await db.connect()
    try:
        old={'coverage':[{'symbol':'EURUSD'},{'symbol':'XAUUSD'}], 'oos_backtest':{'profit_factor':.79}}
        o.last_research_audit=old
        await db.set_kv('last_research_audit',old,1)
        result=await o.get_research_status()
        assert result['last_audit'] is None
        assert result['audit_scope_message']
        assert await db.get_kv('last_research_audit')==old
        assert o.last_research_audit==old
        gold={'coverage':[{'symbol':'XAUUSD'}], 'oos_backtest':{'profit_factor':.9}}
        o.last_research_audit=gold
        assert (await o.get_research_status())['last_audit']==gold
    finally:await db.close()
