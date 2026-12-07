"""
Extended experiments: sweep the modality-dropout probability across several
training-time values, repeat each with multiple random seeds, and evaluate every
run under all seven missing-modality conditions using the standard MOSEI metrics.

dropout_prob 0.0 is the baseline, so the sweep contains the baseline-versus-
dropout comparison as its two ends and everything in between.

Writes experiment_results.json with both the raw per-run numbers and the
per-(dropout, condition) aggregates (mean and std across seeds). Plot it with
plot_experiments.py.

Run after the feature cache (mosei_features.pt) exists:
    python run_experiments.py
    python run_experiments.py --seeds 0 1 2 3 4 --dropouts 0.0 0.1 0.3 0.5 --epochs 20
"""
import argparse
import json
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from dataset import MOSEIDataset
from model import FusionModel
from metrics import compute_metrics

FEATURE_FILE = "mosei_features.pt"

CONDITIONS = {
    "full": {"text": True, "audio": True, "video": True},
    "text_only": {"text": True, "audio": False, "video": False},
    "audio_only": {"text": False, "audio": True, "video": False},
    "video_only": {"text": False, "audio": False, "video": True},
    "text+audio": {"text": True, "audio": True, "video": False},
    "text+video": {"text": True, "audio": False, "video": True},
    "audio+video": {"text": False, "audio": True, "video": True},
}
DEGRADED = [c for c in CONDITIONS if c != "full"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_data(samples, seed):
    g = torch.Generator().manual_seed(seed)
    n = len(samples)
    n_train = int(0.8 * n)
    train_raw, val_raw = random_split(samples, [n_train, n - n_train], generator=g)
    return list(train_raw), list(val_raw)


def train_one(train_samples, val_samples, dims, dropout_prob, seed, epochs, device):
    set_seed(seed)

    train_ds = MOSEIDataset(train_samples, dropout_prob=dropout_prob, train=True)
    val_ds = MOSEIDataset(val_samples, dropout_prob=0.0, train=False)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)

    model = FusionModel(dims["text"], dims["audio"], dims["video"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = torch.nn.MSELoss()

    best_val = float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        for text, audio, video, label in train_loader:
            text, audio, video, label = (
                text.to(device), audio.to(device), video.to(device), label.to(device)
            )
            opt.zero_grad()
            loss = crit(model(text, audio, video), label)
            loss.backward()
            opt.step()

        model.eval()
        val_loss, n_batches = 0.0, 0
        with torch.no_grad():
            for text, audio, video, label in val_loader:
                text, audio, video, label = (
                    text.to(device), audio.to(device), video.to(device), label.to(device)
                )
                val_loss += crit(model(text, audio, video), label).item()
                n_batches += 1
        val_loss /= max(n_batches, 1)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model


def eval_conditions(model, val_samples, dims, device):
    loader = DataLoader(MOSEIDataset(val_samples, dropout_prob=0.0, train=False), batch_size=64)
    out = {}
    model.eval()
    for cond_name, mask in CONDITIONS.items():
        preds, labels = [], []
        with torch.no_grad():
            for text, audio, video, label in loader:
                if not mask["text"]:
                    text = torch.zeros_like(text)
                if not mask["audio"]:
                    audio = torch.zeros_like(audio)
                if not mask["video"]:
                    video = torch.zeros_like(video)
                pred = model(text.to(device), audio.to(device), video.to(device)).cpu()
                preds.extend(pred.tolist())
                labels.extend(label.tolist())
        out[cond_name] = compute_metrics(preds, labels)
    return out


def aggregate(runs):
    """runs: list of dicts {dropout, seed, condition, metrics}. Returns nested
    dropout -> condition -> metric_mean/std."""
    agg = {}
    dropouts = sorted({r["dropout"] for r in runs})
    for d in dropouts:
        agg[str(d)] = {}
        for cond in CONDITIONS:
            rows = [r["metrics"] for r in runs if r["dropout"] == d and r["condition"] == cond]
            agg[str(d)][cond] = {}
            for metric in ("mae", "corr", "acc2", "f1", "acc7"):
                vals = np.array([row[metric] for row in rows], dtype=np.float64)
                agg[str(d)][cond][f"{metric}_mean"] = float(vals.mean())
                agg[str(d)][cond][f"{metric}_std"] = float(vals.std())
    return agg


def main(seeds, dropouts, epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    blob = torch.load(FEATURE_FILE, weights_only=False)
    samples, dims = blob["samples"], blob["dims"]

    runs = []
    total = len(seeds) * len(dropouts)
    i = 0
    for d in dropouts:
        for seed in seeds:
            i += 1
            train_s, val_s = split_data(samples, seed)
            model = train_one(train_s, val_s, dims, d, seed, epochs, device)
            cond_metrics = eval_conditions(model, val_s, dims, device)
            for cond, m in cond_metrics.items():
                runs.append({"dropout": d, "seed": seed, "condition": cond, "metrics": m})
            print(
                f"[{i:>2}/{total}] dropout={d:<4} seed={seed} "
                f"full_mae={cond_metrics['full']['mae']:.4f} "
                f"text_only_mae={cond_metrics['text_only']['mae']:.4f}"
            )

    agg = aggregate(runs)
    result = {
        "config": {"seeds": seeds, "dropouts": dropouts, "epochs": epochs},
        "runs": runs,
        "aggregated": agg,
    }
    with open("experiment_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\nSaved experiment_results.json")

    # Console summary: mean MAE over the degraded conditions, per dropout value.
    print("\nMean MAE across the six degraded conditions (lower is better):")
    for d in sorted({r["dropout"] for r in runs}):
        vals = [
            r["metrics"]["mae"]
            for r in runs
            if r["dropout"] == d and r["condition"] in DEGRADED
        ]
        full = [r["metrics"]["mae"] for r in runs if r["dropout"] == d and r["condition"] == "full"]
        print(
            f"  dropout={d:<4}  full={np.mean(full):.4f}  "
            f"degraded_avg={np.mean(vals):.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--dropouts", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
    )
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    main(args.seeds, args.dropouts, args.epochs)
