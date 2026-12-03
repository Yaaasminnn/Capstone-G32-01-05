import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class CoincidenceNet(nn.Module):
    def __init__(self, in_features: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
            nn.Sigmoid(),  # Predicts [CF_home, CF_ev] bounded in (0, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_training_dataset(
    telemetry_path: str = "15minute_data_newyork.csv",
    metadata_path: str = "metadata.csv",
    n_samples: int = 6000,
    seed: int = 42,
):
    # 1. Load metadata (skip row 0 data-dictionary description)
    meta = pd.read_csv(metadata_path).iloc[1:].copy()
    meta["dataid"] = pd.to_numeric(meta["dataid"], errors="coerce")
    meta["sqft"] = pd.to_numeric(meta["total_square_footage"], errors="coerce")

    # 2. Load 15-minute telemetry and compute gross load (grid + solar) and EV load
    df = pd.read_csv(telemetry_path)
    df["ts"] = pd.to_datetime(df["local_15min"], utc=True)
    df["solar_total"] = df["solar"].fillna(0) + df["solar2"].fillna(0)
    df["gross_load_kw"] = (df["grid"] + df["solar_total"]).clip(lower=0)
    df["ev_kw"] = (df["car1"].fillna(0) + df["car2"].fillna(0)).clip(lower=0)
    df["base_kw"] = (df["gross_load_kw"] - df["ev_kw"]).clip(lower=0)

    # Infer electric heating presence from dedicated electric heater circuits
    home_heat = {}
    for did, grp in df.groupby("dataid"):
        elec_heat_max = max(
            grp["heater1"].fillna(0).max(),
            grp["heater2"].fillna(0).max(),
            grp["heater3"].fillna(0).max(),
        )
        home_heat[did] = 1.0 if elec_heat_max > 0.5 else 0.0

    meta_ny = meta[meta["dataid"].isin(df["dataid"].unique())].set_index("dataid")
    all_ids = sorted(df["dataid"].unique())
    sqft_arr = np.array(
        [
            float(meta_ny.loc[did, "sqft"])
            if did in meta_ny.index and pd.notna(meta_ny.loc[did, "sqft"])
            else 1850.0
            for did in all_ids
        ],
        dtype=np.float32,
    )
    heat_arr = np.array([home_heat[did] for did in all_ids], dtype=np.float32)

    piv_base = df.pivot(index="ts", columns="dataid", values="base_kw").fillna(0)[all_ids]
    piv_ev = df.pivot(index="ts", columns="dataid", values="ev_kw").fillna(0)[all_ids]

    indiv_base_peaks = piv_base.max().values
    indiv_ev_peaks = piv_ev.max()
    ev_capable_ids = [did for did in all_ids if indiv_ev_peaks[did] > 0.5]

    base_matrix = piv_base.values
    ev_matrix = piv_ev[ev_capable_ids].values
    ev_peaks_arr = np.array([indiv_ev_peaks[did] for did in ev_capable_ids], dtype=np.float32)

    rng = np.random.default_rng(seed)
    samples_X, samples_y = [], []

    for _ in range(n_samples):
        n_homes = int(rng.integers(1, len(all_ids) + 1))
        home_idx = rng.choice(len(all_ids), size=n_homes, replace=False)
        n_evs = int(rng.integers(0, min(n_homes, 15) + 1))

        agg_base = base_matrix[:, home_idx].sum(axis=1)
        sum_base_peaks = indiv_base_peaks[home_idx].sum()
        cf_home = float(np.clip(agg_base.max() / max(sum_base_peaks, 1e-6), 0.15, 1.0))

        avg_sqft = float(sqft_arr[home_idx].mean())
        frac_electric = float(heat_arr[home_idx].mean())

        if n_evs == 0:
            avg_ev_kw = 0.0
            cf_ev = 1.0
        else:
            ev_idx = rng.choice(len(ev_capable_ids), size=n_evs, replace=True)
            agg_ev = np.zeros(ev_matrix.shape[0])
            sum_ev_peaks = 0.0
            scale_factor = float(rng.choice([1.0, 1.0, 1.5, 2.0]))
            for k, ei in enumerate(ev_idx):
                shift = int(rng.integers(-4, 5)) if k > 0 else 0
                agg_ev += np.roll(ev_matrix[:, ei], shift) * scale_factor
                sum_ev_peaks += ev_peaks_arr[ei] * scale_factor
            cf_ev = float(np.clip(agg_ev.max() / max(sum_ev_peaks, 1e-6), 0.25, 1.0))
            avg_ev_kw = sum_ev_peaks / n_evs

        samples_X.append([n_homes, avg_sqft, frac_electric, n_evs, avg_ev_kw])
        samples_y.append([cf_home, cf_ev])

    return np.array(samples_X, dtype=np.float32), np.array(samples_y, dtype=np.float32)


def plot_learning_curve(train_losses, val_losses, output_path: str = "learning_curve.png"):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 5), dpi=150)
    plt.plot(epochs, train_losses, label="Train Loss (MSE)", color="#1b4d3e", linewidth=2)
    plt.plot(epochs, val_losses, label="Validation Loss (MSE)", color="#d97706", linewidth=2, linestyle="--")
    plt.title("CoincidenceNet Training & Validation Learning Curve", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch", fontsize=10)
    plt.ylabel("Mean Squared Error (MSE) Loss", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved learning curve plot to {output_path}")


def train_and_export(epochs: int = 60):
    X, y = build_training_dataset()
    torch.manual_seed(42)

    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0)
    X_norm = (X - X_mean) / X_std

    n_train = int(0.85 * len(X_norm))
    perm = torch.randperm(len(X_norm))
    train_ds = TensorDataset(torch.tensor(X_norm[perm[:n_train]]), torch.tensor(y[perm[:n_train]]))
    val_X = torch.tensor(X_norm[perm[n_train:]])
    val_y = torch.tensor(y[perm[n_train:]])

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    model = CoincidenceNet(in_features=5)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion = nn.MSELoss()

    train_losses = []
    val_losses = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0
        for bx, by in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * bx.size(0)
            total_samples += bx.size(0)

        epoch_train_loss = running_loss / total_samples

        model.eval()
        with torch.no_grad():
            val_pred = model(val_X)
            epoch_val_loss = criterion(val_pred, val_y).item()

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {epoch_train_loss:.6f} | Val Loss: {epoch_val_loss:.6f}")

    plot_learning_curve(train_losses, val_losses, "learning_curve.png")

    model.eval()
    with torch.no_grad():
        val_mae = torch.abs(model(val_X) - val_y).mean(dim=0).numpy()
    print(f"Final Validation MAE -> CF_home: {val_mae[0]:.4f}, CF_ev: {val_mae[1]:.4f}")

    # Save PyTorch checkpoint
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "X_mean": X_mean,
            "X_std": X_std,
            "feature_names": ["num_homes", "avg_sqft", "is_electric", "num_evs", "ev_kw"],
            "output_names": ["cf_home", "cf_ev"],
            "train_losses": train_losses,
            "val_losses": val_losses,
        },
        "coincidence_model.pt",
    )

    # Export JSON weights for browser inference
    weights_export = {
        "mean": [round(float(x), 6) for x in X_mean],
        "std": [round(float(x), 6) for x in X_std],
        "layers": [
            {
                "weight": [[round(float(v), 6) for v in row] for row in layer.weight.detach().numpy()],
                "bias": [round(float(b), 6) for b in layer.bias.detach().numpy()],
            }
            for layer in model.net
            if isinstance(layer, nn.Linear)
        ],
    }
    with open("coincidence_weights.json", "w") as f:
        json.dump(weights_export, f, indent=2)
    print("Saved coincidence_model.pt and coincidence_weights.json")


if __name__ == "__main__":
    train_and_export()