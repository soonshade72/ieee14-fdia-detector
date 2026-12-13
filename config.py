from dataclasses import dataclass, field


@dataclass
class BenchmarkConfig:
    # Grid source: "pandapower" (built-in IEEE 14-bus) or "matpower_m" (external .m file)
    grid_source: str = "pandapower"
    matpower_m_path: str = "data/raw/case14.m"

    # Time-series simulation and measurement noise
    n_timesteps: int = 2000
    load_jitter_std: float = 0.06          # Random demand fluctuation around daily curve
    meas_noise_std: float = 0.01           # Gaussian SCADA measurement noise std
    train_frac: float = 0.70               # Chronological fraction used before test split

    # Bad Data Detection (BDD) residual threshold quantile
    bdd_confidence: float = 0.99

    # Stealthy False Data Injection Attack (FDIA) parameters
    attack_rate: float = 0.35              # Fraction of snapshots selected for attack injection
    sparse_k_states: int = 3               # Number of non-zero entries in state shift c
    attack_scale_range: tuple[float, float] = (0.02, 0.12)  # State shift magnitude (rad)

    # Model training and reproducibility
    random_seed: int = 42
    hidden_dim: int = 64
    epochs: int = 25
    batch_size: int = 64
    lr: float = 1e-3
    device: str = "cpu"
    extra_tags: dict[str, str] = field(default_factory=lambda: {"case": "ieee14"})