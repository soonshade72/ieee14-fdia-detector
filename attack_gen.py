import numpy as np
from scipy.stats import chi2


def compute_bdd_threshold(n_meas: int, n_states: int, noise_std: float, confidence: float = 0.99) -> float:
    """
    Theoretical chi-square threshold. Only valid when the measurements are DC-consistent
    and noise is the only source of residual. Kept for reference; the benchmark uses
    `calibrate_bdd_threshold` because the data comes from an AC power flow.
    """
    dof = max(n_meas - n_states, 1)
    return float(chi2.ppf(confidence, df=dof)) * float(noise_std ** 2)


def dc_wls_residual_norm2(z: np.ndarray, H: np.ndarray, reg: float = 1e-6) -> float:
    """Computes squared L2 residual ||z - H x_hat||^2 for DC state estimation."""
    HtH = H.T @ H + reg * np.eye(H.shape[1], dtype=np.float64)
    x_hat = np.linalg.solve(HtH, H.T @ z)
    r = z - H @ x_hat
    return float(np.dot(r, r))


def calibrate_bdd_threshold(Z_benign: np.ndarray, idx_dc: np.ndarray, H_sub: np.ndarray,
                            confidence: float = 0.99) -> float:
    """
    Empirical BDD threshold: the `confidence` quantile of the DC residuals of benign
    snapshots. This absorbs the AC-vs-DC model mismatch, which a chi-square threshold
    cannot account for.
    """
    res = np.array([dc_wls_residual_norm2(z[idx_dc], H_sub) for z in Z_benign], dtype=np.float64)
    return float(np.quantile(res, confidence))


def generate_stealthy_fdia_dataset(
    Z_clean: np.ndarray,
    Z_obs: np.ndarray,
    H_dc: np.ndarray,
    n_lines: int,
    n_buses: int,
    cfg,
):
    """
    Injects sparse stealthy FDIA vectors a = H c into selected snapshots and keeps only
    those whose DC WLS residual stays at or below the BDD threshold.

    `n_lines` is the number of branches (lines + transformers) in the measurement vector.
    H_dc is in MW/rad, so a = H c is already in MW. Only the active-power channels
    (branch flows and bus injections) are perturbed, which is what a DC-model attacker
    can do consistently; Q and Vm channels are left untouched.

    Returns:
        Z_bench:      (T, M) measurement matrix with stealthy attacks applied
        labels:       (T,) 1 if a stealthy attack was applied, else 0
        attack_masks: (T, M) mask of perturbed sensor channels
        bdd_tau:      empirical BDD squared-residual threshold
        idx_dc:       indices in z corresponding to active flows and bus injections
        H_sub:        submatrix of H_dc aligned with idx_dc
    """
    rng = np.random.default_rng(cfg.random_seed + 101)
    T, M = Z_obs.shape
    n_angles = H_dc.shape[1]

    # z = [p_from (n_lines), q_from (n_lines), p_inj (n_buses), q_inj (n_buses), vm (n_buses)]
    sl_p_flow = slice(0, n_lines)
    sl_p_inj = slice(2 * n_lines, 2 * n_lines + n_buses)

    idx_dc = np.concatenate([
        np.arange(0, n_lines),
        np.arange(2 * n_lines, 2 * n_lines + n_buses),
    ])
    H_sub = H_dc[: len(idx_dc), :]
    if H_sub.shape[0] != n_lines + n_buses:
        raise ValueError(
            f"H_dc has {H_dc.shape[0]} rows but {n_lines + n_buses} are expected "
            "(branches + buses). Check that the H matrix covers every measured branch."
        )

    bdd_tau = calibrate_bdd_threshold(Z_obs, idx_dc, H_sub, cfg.bdd_confidence)

    Z_bench = Z_obs.copy()
    labels = np.zeros(T, dtype=np.int64)
    attack_masks = np.zeros((T, M), dtype=np.float32)

    n_attacks = int(T * cfg.attack_rate)
    chosen = rng.choice(np.arange(T), size=min(n_attacks, T), replace=False)

    for idx in chosen:
        c = np.zeros(n_angles, dtype=np.float64)
        k_active = min(cfg.sparse_k_states, n_angles)
        active_angles = rng.choice(n_angles, size=k_active, replace=False)
        signs = rng.choice([-1.0, 1.0], size=k_active)
        mags = rng.uniform(cfg.attack_scale_range[0], cfg.attack_scale_range[1], size=k_active)
        c[active_angles] = signs * mags

        a_dc = H_sub @ c  # MW
        a_full = np.zeros(M, dtype=np.float64)
        a_full[sl_p_flow] = a_dc[:n_lines]
        a_full[sl_p_inj] = a_dc[n_lines:]

        z_candidate = Z_obs[idx] + a_full
        res_norm2 = dc_wls_residual_norm2(z_candidate[idx_dc], H_sub)

        if res_norm2 <= bdd_tau:
            Z_bench[idx] = z_candidate
            labels[idx] = 1
            attack_masks[idx] = (np.abs(a_full) > 1e-6).astype(np.float32)

    return Z_bench, labels, attack_masks, bdd_tau, idx_dc, H_sub
