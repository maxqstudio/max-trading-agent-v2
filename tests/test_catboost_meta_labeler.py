from __future__ import annotations

import numpy as np

from backend.evolution.meta_labeler import _HAS_CATBOOST, CalibratedMetaLabeler


def _synthetic_meta_dataset(n: int = 120, n_feat: int = 24):
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(n, n_feat))
    logits = 1.4 * x[:, 0] - 0.9 * x[:, 1] + 0.6 * x[:, 2]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (probs > 0.5).astype(np.int64)
    return x, y


def test_meta_labeler_catboost_fit_predict_and_pickle_roundtrip(tmp_path):
    x, y = _synthetic_meta_dataset()
    ml = CalibratedMetaLabeler(random_state=42)
    info = ml.fit_purged_walk_forward(x, y, embargo_bars=3, min_samples=20)
    assert info["trained"] == 1.0
    assert ml.trained is True
    expected_backend = "catboost" if _HAS_CATBOOST else "hist_gb"
    assert ml.backend == expected_backend
    assert ml.diagnostics()["backend"] == expected_backend
    assert ml.n_features == x.shape[1]

    preds = ml.predict_proba_batch(x[-10:])
    assert preds.shape == (10,)
    assert np.all((preds >= 0.0) & (preds <= 1.0))

    # Extra appended features at inference time are sliced safely
    x_wider = np.hstack([x[-5:], np.zeros((5, 3))])
    assert ml.predict_proba_batch(x_wider).shape == (5,)

    # Pickle save/load roundtrip preserves exact predictions & backend
    snap = tmp_path / "ml_catboost.pkl"
    ml.save(snap)
    restored = CalibratedMetaLabeler()
    assert restored.load(snap) is True
    assert restored.backend == expected_backend
    assert np.allclose(restored.predict_proba_batch(x[-10:]), preds)


def test_meta_labeler_explicit_hist_gb_fallback():
    x, y = _synthetic_meta_dataset()
    ml = CalibratedMetaLabeler(random_state=42, preferred_backend="hist_gb")
    info = ml.fit_purged_walk_forward(x, y, embargo_bars=3, min_samples=20)
    assert info["trained"] == 1.0
    assert ml.backend == "hist_gb"
    assert ml.diagnostics()["backend"] == "hist_gb"
