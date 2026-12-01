import pytest
from backend.evolution.experience_hub import UnifiedExperienceHub
from backend.features.dataset import META_FEATURE_NAMES
from backend.storage.database import Database
from test_journal_origin import trade


@pytest.mark.asyncio
async def test_restored_training_includes_all_sources_and_paper_modes_with_cutoff(tmp_path):
    db=Database(tmp_path/"samples.db")
    await db.connect()
    hub=UnifiedExperienceHub(db)
    try:
        index=0
        for source,books in [("BACKTEST",["training_ground"]),("PAPER",["raw","ml","ml_dl","full","veto"]),
                             ("SHADOW",["shadow","shadow_raw"]),("LIVE",["mt5_demo","mt5_real"])]:
            for book in books:
                index+=1
                await hub.record(trade(str(index)),source=source,book=book,features=[index]*len(META_FEATURE_NAMES))
        future=trade("future").model_copy(update={"open_time":3,"close_time":6})
        await hub.record(future,source="PAPER",book="full",features=[99]*len(META_FEATURE_NAMES))
        x,y,w=await hub.training_samples(train_cut=5)
        assert set(x[:,0])==set(range(1,index+1))
        assert len(x)==index and len(y)==len(w)==index
        assert len(await db.list_experiences())==index+1
    finally:await db.close()
