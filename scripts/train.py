"""
Step 3: Train the fusion model.

Run twice, once per variant:
  python train.py --dropout_prob 0.0 --out_path variant_a_baseline.pt
  python train.py --dropout_prob 0.3 --out_path variant_b_dropout.pt

The train/val split is seeded so that evaluate.py uses the same held-out set.
"""
import argparse
import torch
from torch.utils.data import DataLoader, random_split

from dataset import MOSEIDataset
from model import FusionModel

SEED = 42
FEATURE_FILE = "mosei_features.pt"


def main(dropout_prob, out_path, epochs, batch_size, lr):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    blob = torch.load(FEATURE_FILE, weights_only=False)
    samples = blob["samples"]
    dims = blob["dims"]

    generator = torch.Generator().manual_seed(SEED)
    n = len(samples)
    n_train = int(0.8 * n)
    n_val = n - n_train
    train_raw, val_raw = random_split(samples, [n_train, n_val], generator=generator)

    train_ds = MOSEIDataset(list(train_raw), dropout_prob=dropout_prob, train=True)
    val_ds = MOSEIDataset(list(val_raw), dropout_prob=0.0, train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = FusionModel(dims["text"], dims["audio"], dims["video"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.MSELoss()

    best_val = float("inf")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for text, audio, video, label in train_loader:
            text, audio, video, label = (
                text.to(device),
                audio.to(device),
                video.to(device),
                label.to(device),
            )
            optimizer.zero_grad()
            pred = model(text, audio, video)
            loss = criterion(pred, label)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for text, audio, video, label in val_loader:
                text, audio, video, label = (
                    text.to(device),
                    audio.to(device),
                    video.to(device),
                    label.to(device),
                )
                val_loss += criterion(model(text, audio, video), label).item()
        val_loss /= max(len(val_loader), 1)

        print(
            f"Epoch {epoch + 1:>2}/{epochs}  "
            f"train_loss={train_loss / max(len(train_loader), 1):.4f}  "
            f"val_loss={val_loss:.4f}"
        )

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"state_dict": model.state_dict(), "dims": dims}, out_path)

    print(f"Best val loss {best_val:.4f}. Saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dropout_prob", type=float, default=0.0)
    parser.add_argument("--out_path", type=str, default="model.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    main(args.dropout_prob, args.out_path, args.epochs, args.batch_size, args.lr)
