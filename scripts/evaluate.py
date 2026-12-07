"""
Step 4: Evaluate both trained models under every missing-modality condition.

For each model, measures mean absolute error on the held-out set with all
modalities present, each single modality alone, and each pair. Writes
results.json for plotting.
"""
import json
import torch
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import mean_absolute_error

from dataset import MOSEIDataset
from model import FusionModel

SEED = 42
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

VARIANTS = [
    ("baseline", "variant_a_baseline.pt"),
    ("dropout_trained", "variant_b_dropout.pt"),
]


def get_val_loader(samples):
    generator = torch.Generator().manual_seed(SEED)
    n = len(samples)
    n_train = int(0.8 * n)
    n_val = n - n_train
    _, val_raw = random_split(samples, [n_train, n_val], generator=generator)
    val_ds = MOSEIDataset(list(val_raw), dropout_prob=0.0, train=False)
    return DataLoader(val_ds, batch_size=64)


def evaluate(model, loader, mask, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for text, audio, video, label in loader:
            if not mask["text"]:
                text = torch.zeros_like(text)
            if not mask["audio"]:
                audio = torch.zeros_like(audio)
            if not mask["video"]:
                video = torch.zeros_like(video)
            text, audio, video = text.to(device), audio.to(device), video.to(device)
            pred = model(text, audio, video).cpu()
            preds.extend(pred.tolist())
            labels.extend(label.tolist())
    return mean_absolute_error(labels, preds)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(FEATURE_FILE, weights_only=False)
    samples = blob["samples"]
    loader = get_val_loader(samples)

    results = {}
    for variant_name, path in VARIANTS:
        ckpt = torch.load(path, weights_only=False)
        dims = ckpt["dims"]
        model = FusionModel(dims["text"], dims["audio"], dims["video"]).to(device)
        model.load_state_dict(ckpt["state_dict"])

        results[variant_name] = {}
        for cond_name, mask in CONDITIONS.items():
            mae = evaluate(model, loader, mask, device)
            results[variant_name][cond_name] = mae
            print(f"{variant_name:>16} | {cond_name:>12} | MAE = {mae:.4f}")

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results.json")


if __name__ == "__main__":
    main()
