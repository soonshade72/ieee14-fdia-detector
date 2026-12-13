import numpy as np
import pandapower as pp
import pandapower.networks as pn


def load_ieee14_net(source: str = "pandapower", m_path: str = ""):
    """Loads the IEEE 14-bus test case from pandapower or a MATPOWER .m file."""
    if source == "pandapower":
        return pn.case14()
    if source == "matpower_m":
        from pandapower.converter import from_mpc

        return from_mpc(m_path, f_variable_name="mpc")
    raise ValueError(f"Unsupported grid_source: {source}")


def _branch_list(net):
    """
    Returns [(from_bus, to_bus, susceptance_pu), ...] for every in-service lines AND
    transformer, in the same order as the measurement vector
    (all lines first, then all transformers).
    """
    if not net.line["in_service"].all() or not net.trafo["in_service"].all():
        raise NotImplementedError("Out-of-service branches are not supported.")

    branches = []
    for _, ln in net.line.iterrows():
        f_bus, t_bus = int(ln["from_bus"]), int(ln["to_bus"])
        z_base = (float(net.bus.loc[f_bus, "vn_kv"]) ** 2) / float(net.sn_mva)
        x_pu = float(ln["x_ohm_per_km"]) * float(ln["length_km"]) / z_base / float(ln.get("parallel", 1))
        branches.append((f_bus, t_bus, 1.0 / max(x_pu, 1e-4)))

    for _, tr in net.trafo.iterrows():
        vk = float(tr["vk_percent"]) / 100.0
        vkr = float(tr["vkr_percent"]) / 100.0
        z_pu_trafo_base = vk  # |z| on the transformer's own MVA base
        x_pu_trafo_base = np.sqrt(max(z_pu_trafo_base ** 2 - vkr ** 2, 0.0))
        x_pu = x_pu_trafo_base * float(net.sn_mva) / float(tr["sn_mva"]) / float(tr.get("parallel", 1))
        branches.append((int(tr["hv_bus"]), int(tr["lv_bus"]), 1.0 / max(x_pu, 1e-4)))
    return branches


def build_dc_measurement_matrix(net):
    """
    Builds a DC measurement matrix H mapping non-slack bus voltage angles (radians)
    to active branch power flows (from-bus) and net active bus power injections.

    Rows: [lines..., transformers..., bus 0 .. bus N-1].
    Units: MW per radian (per-unit susceptance multiplied by net.sn_mva), so H @ c is
    directly in MW and matches the units of the simulated measurements.
    """
    pp.runpp(net, calculate_voltage_angles=True)
    n_bus = len(net.bus)
    slack_buses = set(net.ext_grid["bus"].values)
    non_slack = [b for b in range(n_bus) if b not in slack_buses]
    angle_idx = {b: i for i, b in enumerate(non_slack)}
    n_ang = len(non_slack)

    branches = _branch_list(net)
    H_flow = np.zeros((len(branches), n_ang), dtype=np.float64)
    B_bus = np.zeros((n_bus, n_ang), dtype=np.float64)

    for k, (f, t, b) in enumerate(branches):
        # Flow from f to t: b * (theta_f - theta_t)
        if f in angle_idx:
            H_flow[k, angle_idx[f]] += b
            B_bus[f, angle_idx[f]] += b
            B_bus[t, angle_idx[f]] -= b
        if t in angle_idx:
            H_flow[k, angle_idx[t]] -= b
            B_bus[t, angle_idx[t]] += b
            B_bus[f, angle_idx[t]] -= b

    H = np.vstack([H_flow, B_bus]) * float(net.sn_mva)
    return H, non_slack, angle_idx


def simulate_timeseries(cfg):
    """
    Simulates multi-step AC power flows over a daily demand curve with random jitter.

    Returns:
        Z_clean: (T, M) clean measurements
                 [p_from_mw, q_from_mvar, p_inj_mw, q_inj_mvar, vm_pu]
                 (the "from" flows cover all lines followed by all transformers)
        Z_obs:   (T, M) noisy SCADA measurements
        X_state: (T, 2*N) true states [va_deg, vm_pu]
        H_dc:    (M_dc, N-1) DC measurement matrix in MW/rad
        n_lines: number of branches (lines + transformers) in the network
        n_buses: number of buses in the network
    """
    rng = np.random.default_rng(cfg.random_seed)
    net = load_ieee14_net(cfg.grid_source, cfg.matpower_m_path)
    base_p_mw = net.load["p_mw"].to_numpy().copy()
    base_q_mvar = net.load["q_mvar"].to_numpy().copy()

    H_dc, _, _ = build_dc_measurement_matrix(net)

    t_grid = np.linspace(0, 2.0 * np.pi * (cfg.n_timesteps / 24.0), cfg.n_timesteps)
    daily_profile = 1.0 + 0.22 * np.sin(t_grid - np.pi / 2.0) + 0.08 * np.cos(2.0 * t_grid)

    Z_clean_list, X_list = [], []
    for t in range(cfg.n_timesteps):
        scale = daily_profile[t] * (1.0 + rng.normal(0.0, cfg.load_jitter_std))
        scale = float(np.clip(scale, 0.5, 1.5))
        net.load["p_mw"] = base_p_mw * scale
        net.load["q_mvar"] = base_q_mvar * scale

        pp.runpp(net, calculate_voltage_angles=True)

        p_from = np.concatenate([net.res_line["p_from_mw"].to_numpy(), net.res_trafo["p_hv_mw"].to_numpy()])
        q_from = np.concatenate([net.res_line["q_from_mvar"].to_numpy(), net.res_trafo["q_hv_mvar"].to_numpy()])
        p_inj = -net.res_bus["p_mw"].to_numpy()
        q_inj = -net.res_bus["q_mvar"].to_numpy()
        vm = net.res_bus["vm_pu"].to_numpy()
        va = net.res_bus["va_degree"].to_numpy()

        z_t = np.concatenate([p_from, q_from, p_inj, q_inj, vm])
        x_t = np.concatenate([va, vm])
        Z_clean_list.append(z_t)
        X_list.append(x_t)

    Z_clean = np.vstack(Z_clean_list)
    X_state = np.vstack(X_list)
    noise = rng.normal(0.0, cfg.meas_noise_std, size=Z_clean.shape)
    Z_obs = Z_clean + noise
    n_branches = len(net.line) + len(net.trafo)
    return Z_clean, Z_obs, X_state, H_dc, n_branches, len(net.bus)
