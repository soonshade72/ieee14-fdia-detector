from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from attack_gen import generate_stealthy_fdia_dataset
from config import BenchmarkConfig
from detectors import (
    bdd_anomaly_scores,
    train_and_score_autoencoder,
    train_and_score_iforest,
)
from evaluate import chronological_split, evaluate_scores
from grid_sim import simulate_timeseries


def save_comparison_chart(df_results: pd.DataFrame, out_path: Path) -> Path:
    """Saves a grouped bar chart of ROC-AUC, F1, Precision, and Recall across detectors."""
    metrics = ["roc_auc", "f1", "precision", "recall"]
    labels = ["ROC-AUC", "F1", "Precision", "Recall"]
    detectors = df_results["detector"].tolist()

    x = np.arange(len(metrics))
    width = 0.8 / max(len(detectors), 1)

    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
    for pos, (_, row) in enumerate(df_results.iterrows()):
        vals = [0.0 if pd.isna(row[m]) else float(row[m]) for m in metrics]
        offsets = x + (pos - (len(detectors) - 1) / 2.0) * width
        bars = ax.bar(offsets, vals, width=width * 0.9, label=row["detector"])
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.02,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_title("IEEE 14-Bus Stealthy FDIA Detector Comparison", fontsize=11, pad=12)
    ax.set_ylabel("Score", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0.0, 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    chart_file = out_path / "detector_comparison.png"
    fig.savefig(chart_file, dpi=300)
    plt.close(fig)
    return chart_file


def _score_with_calibration(score_fn, x_fit, x_cal, x_te, cfg):
    """Fits on x_fit, then scores calibration (benign, held-out) and test data together."""
    scores = score_fn(x_fit, np.vstack([x_cal, x_te]), cfg)
    return scores[len(x_cal):], scores[: len(x_cal)]


def main(save_csv: bool = True, out_dir: str = "results", calib_frac: float = 0.2):
    cfg = BenchmarkConfig()

    # 1. Simulate time-series IEEE 14-bus power flows and noisy SCADA measurements
    z_clean, z_obs, _, h_dc, n_lines, n_buses = simulate_timeseries(cfg)

    # 2. Generate stealthy FDIA vectors filtered below the (empirical) BDD threshold
    z_bench, labels, _, bdd_tau, idx_dc, h_sub = generate_stealthy_fdia_dataset(
        z_clean, z_obs, h_dc, n_lines, n_buses, cfg
    )

    # 3. Split chronologically and normalize strictly on benign training snapshots
    x_benign_tr, x_te, y_te, split_idx = chronological_split(
        z_bench, labels, train_frac=cfg.train_frac
    )
    z_te_raw = z_bench[split_idx:]
    z_benign_tr_raw = z_bench[:split_idx][labels[:split_idx] == 0]

    # Hold out the latest benign training snapshots to calibrate alarm thresholds,
    # so thresholds never use test labels.
    n_cal = max(int(len(x_benign_tr) * calib_frac), 1)
    x_fit, x_cal = x_benign_tr[:-n_cal], x_benign_tr[-n_cal:]

    # 4. Evaluate BDD baseline and unsupervised anomaly detectors
    bdd_te = bdd_anomaly_scores(z_te_raw, idx_dc, h_sub)
    bdd_cal = bdd_anomaly_scores(z_benign_tr_raw[-n_cal:], idx_dc, h_sub)
    if_te, if_cal = _score_with_calibration(train_and_score_iforest, x_fit, x_cal, x_te, cfg)
    ae_te, ae_cal = _score_with_calibration(train_and_score_autoencoder, x_fit, x_cal, x_te, cfg)

    results = [
        evaluate_scores("BDD Residual (Baseline)", y_te, bdd_te, ref_scores=bdd_cal),
        evaluate_scores("Isolation Forest", y_te, if_te, ref_scores=if_cal),
        evaluate_scores("Autoencoder MSE", y_te, ae_te, ref_scores=ae_cal),
    ]
    df_results = pd.DataFrame(results)

    print(f"Grid source: {cfg.grid_source} | Timesteps: {cfg.n_timesteps}")
    print(f"BDD threshold (tau, empirical {cfg.bdd_confidence:.0%} quantile): {bdd_tau:.6f}")
    print(
        f"Stealthy attacked snapshots: {int(labels.sum())} / {len(labels)} "
        f"(Test set: {int(y_te.sum())} / {len(y_te)})"
    )
    print("\nBenchmark Results (threshold from held-out benign data, target ~5% FPR):")
    print(df_results.to_string(index=False))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if save_csv:
        csv_file = out_path / "sample_metrics.csv"
        df_results.to_csv(csv_file, index=False)
        print(f"\nSaved metrics to {csv_file}")
    chart_file = save_comparison_chart(df_results, out_path)
    print(f"Saved chart to {chart_file}")
    return df_results


if __name__ == "__main__":
    main()
