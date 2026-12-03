from copy import deepcopy
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
import pytest
from backend.core.models import utc_now_ms
from test_paper_cohorts import setup,scan


@pytest.mark.parametrize("verdict",["off","approve","reject"])
@pytest.mark.asyncio
async def test_previous_online_learning_uses_each_selected_closed_outcome_once(tmp_path,monkeypatch,verdict):
    orch,db=setup(tmp_path)
    if verdict!="off":
        orch.supervisor=SimpleNamespace(active=True,uses_per_trade_review=lambda _:True,
            review=AsyncMock(return_value=SimpleNamespace(error="",allows_entry=verdict=="approve",size_multiplier=1.)))
    one=Mock(wraps=orch.bandit.update)
    two=Mock(wraps=orch.rl_exit.update_from_closed_trade)
    monkeypatch.setattr(orch.bandit,"update",one)
    monkeypatch.setattr(orch.rl_exit,"update_from_closed_trade",two)
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        await asyncio.gather(*orch._cohort_tasks)
        tick=orch.ticks["XAUUSD"].model_copy(update={"bid":2670.,"ask":2670.1})
        await orch._update_paper_positions_on_tick(tick,utc_now_ms()//1000)
        await orch._update_paper_positions_on_tick(tick,utc_now_ms()//1000)
        assert one.call_count==two.call_count==1
        assert len(await db.list_trades())==(2 if verdict=="approve" else 1)
        assert len(await db.list_experiences())==1
        state=await db.get_kv("rl_unified_online_v1")
        assert len(state["receipts"])==1
        restored,_=setup(tmp_path)
        restored.db=db
        await restored.initialize_from_storage()
        assert restored.bandit.to_dict()==orch.bandit.to_dict()
        assert restored.rl_exit.to_dict()==orch.rl_exit.to_dict()
        assert restored.online_rl_ids==orch.online_rl_ids
    finally:
        await orch.stop_background_tasks()
        await db.close()


@pytest.mark.asyncio
async def test_learning_receipt_prevents_update_after_close_retry(tmp_path,monkeypatch):
    orch,db=setup(tmp_path)
    await db.connect()
    try:
        await scan(orch,monkeypatch)
        p=orch.paper_books["full"].positions["XAUUSD"]
        now=utc_now_ms()//1000
        await orch._learn_from_unvetoed(p,.5,25.,now)
        before=deepcopy(orch.bandit.to_dict()),deepcopy(orch.rl_exit.to_dict())
        await orch._learn_from_unvetoed(p,.5,25.,now)
        assert (orch.bandit.to_dict(),orch.rl_exit.to_dict())==before
        assert len(orch.online_rl_ids)==1
    finally:await db.close()
