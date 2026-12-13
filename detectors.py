import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from torch.utils.data import DataLoader, TensorDataset

from attack_gen import dc_wls_residual_norm2


def bdd_anomaly_scores(Z: np.ndarray, idx_dc: np.ndarray, H_sub: np.ndarray) -> np.ndarray:
    """Computes DC WLS squared residual per snapshot; higher score means higher anomaly."""
    return np.array([dc_wls_residual_norm2(z[idx_dc], H_sub) for z in Z], dtype=np.float64)


class AutoencoderDetector(nn.Module):
    """Bottleneck feedforward autoencoder for unsupervised anomaly scoring."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        bottleneck_dim = max(hidden_dim // 2, 4)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def train_and_score_autoencoder(
    X_train_norm: np.ndarray,
    X_eval_norm: np.ndarray,
    cfg,
) -> np.ndarray:
    """Trains the autoencoder on normalized benign snapshots and returns per-sample MSE."""
    torch.manual_seed(cfg.random_seed)
    device = torch.device(cfg.device)

    model = AutoencoderDetector(input_dim=X_train_norm.shape[1], hidden_dim=cfg.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    criterion = nn.MSELoss()

    dataset = TensorDataset(torch.tensor(X_train_norm, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=min(cfg.batch_size, max(len(dataset), 1)), shuffle=True)

    model.train()
    for _ in range(cfg.epochs):
        for (xb,) in loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            recon = model(xb)
            loss = criterion(recon, xb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        xe = torch.tensor(X_eval_norm, dtype=torch.float32, device=device)
        recon_eval = model(xe).cpu().numpy()

    return np.mean((X_eval_norm - recon_eval) ** 2, axis=1)


def train_and_score_iforest(
    X_train_norm: np.ndarray,
    X_eval_norm: np.ndarray,
    cfg,
) -> np.ndarray:
    """Fits an Isolation Forest on normalized benign snapshots and returns anomaly scores."""
    clf = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=cfg.random_seed,
        n_jobs=-1,
    )
    clf.fit(X_train_norm)
    return -clf.decision_function(X_eval_norm)