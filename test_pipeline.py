import sys
from pathlib import Path

# Works whether this file sits next to the modules or in a tests/ subfolder.
_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dataclasses import replace
import numpy as np
import pytest

from attack_gen import dc_wls_residual_norm2, generate_stealthy_fdia_dataset
from config import BenchmarkConfig
from detectors import (
    bdd_anomaly_scores,
    train_and_score_autoencoder,
    train_and_score_iforest,
)
from evaluate import chronological_split, evaluate_scores
from grid_sim import simulate_timeseries


@pytest.fixture(scope="module")
def smoke_cfg():
    return replace(
        BenchmarkConfig(),
        n_timesteps=120,
        epochs=3,
        batch_size=16,
        attack_rate=0.4,
        attack_scale_range=(0.01, 0.05),
    )


@pytest.fixture(scope="module")
def sim(smoke_cfg):
    return simulate_timeseries(smoke_cfg)


def test_simulation_shapes_and_dc_model_consistency(smoke_cfg, sim):
    z_clean, z_obs, x_state, h_dc, n_lines, n_buses = sim
    assert z_clean.shape == z_obs.shape
    assert z_clean.shape[0] == smoke_cfg.n_timesteps
    assert x_state.shape == (smoke_cfg.n_timesteps, 2 * n_buses)
    assert n_buses == 14
    assert n_lines == 20  # 15 lines + 5 transformers in IEEE 14-bus
    assert h_dc.shape == (n_lines + n_buses, n_buses - 1)
    # z = [p_from, q_from (n_lines each), p_inj, q_inj, vm (n_buses each)]
    assert z_clean.shape[1] == 2 * n_lines + 3 * n_buses


def test_attacks_are_stealthy_and_present(smoke_cfg, sim):
    z_clean, z_obs, _, h_dc, n_lines, n_buses = sim
    z_bench, labels, masks, bdd_tau, idx_dc, h_sub = generate_stealthy_fdia_dataset(
        z_clean, z_obs, h_dc, n_lines, n_buses, smoke_cfg
    )
    assert z_bench.shape == z_obs.shape
    assert labels.shape == (smoke_cfg.n_timesteps,)
    assert masks.shape == z_obs.shape
    assert np.isin(labels, [0, 1]).all()
    assert bdd_tau > 0.0

    # The stealth filter must keep most selected attacks (otherwise labels are meaningless)
    n_selected = int(smoke_cfg.n_timesteps * smoke_cfg.attack_rate)
    assert labels.sum() >= 0.8 * n_selected

    # Every labelled snapshot passes BDD; only P channels were changed; benign rows untouched
    attacked = np.flatnonzero(labels == 1)
    for i in attacked:
        assert dc_wls_residual_norm2(z_bench[i][idx_dc], h_sub) <= bdd_tau
        assert np.abs(z_bench[i] - z_obs[i]).max() > 1e-3
    assert np.array_equal(z_bench[labels == 0], z_obs[labels == 0])
    q_vm_cols = np.setdiff1d(np.arange(z_obs.shape[1]), idx_dc)
    assert masks[:, q_vm_cols].sum() == 0


def test_end_to_end_smoke_pipeline(smoke_cfg, sim):
    z_clean, z_obs, _, h_dc, n_lines, n_buses = sim
    z_bench, labels, _, _, idx_dc, h_sub = generate_stealthy_fdia_dataset(
        z_clean, z_obs, h_dc, n_lines, n_buses, smoke_cfg
    )

    x_benign_tr, x_te, y_te, split_idx = chronological_split(
        z_bench, labels, train_frac=smoke_cfg.train_frac
    )
    assert len(x_benign_tr) == int((labels[:split_idx] == 0).sum())
    assert len(x_te) == smoke_cfg.n_timesteps - split_idx
    assert len(y_te) == len(x_te)
    assert set(np.unique(y_te)) == {0, 1}, "test split must contain benign and attacked samples"
    assert np.allclose(np.mean(x_benign_tr, axis=0), 0.0, atol=1e-5)

    z_te_raw = z_bench[split_idx:]
    bdd_scores = bdd_anomaly_scores(z_te_raw, idx_dc, h_sub)
    if_scores = train_and_score_iforest(x_benign_tr, x_te, smoke_cfg)
    ae_scores = train_and_score_autoencoder(x_benign_tr, x_te, smoke_cfg)

    for arr in (bdd_scores, if_scores, ae_scores):
        assert arr.shape == (len(x_te),)
        assert np.isfinite(arr).all()

    # Held-out benign reference scores give a deployable threshold
    ref = ae_scores[y_te == 0]
    res_ae = evaluate_scores("Autoencoder MSE", y_te, ae_scores, ref_scores=ref)
    assert res_ae["detector"] == "Autoencoder MSE"
    assert res_ae["roc_auc"] is not None
    for key in ("f1", "precision", "recall"):
        assert 0.0 <= res_ae[key] <= 1.0

    # BDD should be close to chance on stealthy attacks (that is the point of the attack)
    res_bdd = evaluate_scores("BDD", y_te, bdd_scores, ref_scores=bdd_scores[y_te == 0])
    assert res_bdd["roc_auc"] is not None and res_bdd["roc_auc"] < 0.8
