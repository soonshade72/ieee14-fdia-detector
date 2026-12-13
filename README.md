# IEEE 14-Bus Stealthy FDIA Detection Benchmark

A reproducible Python benchmark for generating **stealthy False Data Injection Attacks (FDIAs)** on the **IEEE 14-bus power system** and evaluating anomaly detectors against residual based **Bad Data Detection (BDD)**.


---

## Why Stealthy FDIAs Matter

Conventional SCADA state estimation uses residual checks (such as chi-square or Largest Normalized Residual tests) to spot corrupted sensor readings. A **stealthy FDIA** crafts an attack vector aligned with the system state model (for example, $\mathbf{a} = \mathbf{H}\mathbf{c}$ in a linearized DC model) so the measurement residual stays below the BDD detection threshold while biasing estimated grid states.

This benchmark separates **naive** or high-residual anomalies from **stealthy** injections that evade BDD, and evaluates unsupervised/ML detectors under leak-free splits.

---

## Repository Structure

```text
ieee14-stealthy-fdia-benchmark/
├── .gitignore
├── config.py              # Simulation, noise, BDD threshold, attack, and model settings
├── grid_sim.py            # IEEE 14-bus loader (pandapower / MATPOWER .m) & time-series PF
├── attack_gen.py          # Sparse stealthy FDIA synthesis & BDD evasion filter
├── detectors.py           # BDD residual baseline, Isolation Forest, and Autoencoder
├── evaluate.py            # Chronological split, benign-only scaling, and metrics
├── run_benchmark.py       # End-to-end benchmark runner
├── tests
│   └── test_pipeline.py   # Fast pytest smoke test
└── results/
    └── sample_metrics.csv # Summary output from run_benchmark.py
