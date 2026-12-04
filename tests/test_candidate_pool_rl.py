import pytest
from backend.core.models import MarketRegime,Side,TradeSignal,DLPrediction
from test_paper_cohorts import setup,scan


@pytest.mark.asyncio
async def test_original_rl1_selection_precedes_ml_and_does_not_rerank_after_rejection(tmp_path,monkeypatch):
    orch,db=setup(tmp_path)
    order=[]
    def weights(*a,**kw):
        order.append("RL1")
        return {"liquidity_sweep":1.,"micro_breakout":0.}
    def probability(x):
        order.append("ML")
        return .01 if x[5] else .8
    monkeypatch.setattr(orch.bandit,"get_weights",weights)
    monkeypatch.setattr(orch.ml_labeler,"predict_win_probability",probability)
    base=dict(symbol="XAUUSD",side=Side.BUY,entry_price=2650.1,sl_price=2645.,tp_price=2660.,atr=2.,regime=MarketRegime.RANGING)
    candidates=[TradeSignal(**base,strategy_id="liquidity_sweep",confidence=.9),TradeSignal(**base,strategy_id="micro_breakout",confidence=.7)]
    await db.connect()
    try:
        await scan(orch,monkeypatch,probability=None,candidates=candidates)
        assert order==["RL1","ML"]
        assert not orch.paper_snapshot()["positions"]
        frame=orch.signal_diagnostics[0]
        assert frame["strategy"]=="liquidity_sweep" and frame["stages"]["ML"]["status"]=="REJECT"
    finally:await db.close()


def test_meta_labeler_uses_catboost_or_calibrated_hist_gradient_boosting():
    import numpy as np
    from backend.evolution.meta_labeler import _HAS_CATBOOST, CalibratedMetaLabeler
    from backend.features.dataset import META_FEATURE_NAMES
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng=np.random.default_rng(42)
    x=rng.normal(size=(80,len(META_FEATURE_NAMES)))
    y=(x[:,0]>0).astype(int)
    ml=CalibratedMetaLabeler()
    ml.fit_purged_walk_forward(x,y)
    if _HAS_CATBOOST:
        assert ml.backend=="catboost"
    else:
        assert isinstance(ml.model,CalibratedClassifierCV)
        assert isinstance(ml.model.estimator,HistGradientBoostingClassifier)
    ml_fb=CalibratedMetaLabeler(preferred_backend="hist_gb")
    ml_fb.fit_purged_walk_forward(x,y)
    assert isinstance(ml_fb.model,CalibratedClassifierCV)
    assert isinstance(ml_fb.model.estimator,HistGradientBoostingClassifier)
