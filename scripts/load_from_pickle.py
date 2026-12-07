"""
Fallback data path: build mosei_features.pt from a pre-aligned MOSEI pickle,
without touching CMU's (frequently offline) download server.

Use this instead of download_mosei.py + extract_features.py when the CMU
download times out. The rest of the pipeline (train.py, evaluate.py,
plot_results.py) is unchanged.

The pre-aligned pickle used here is mosei_senti_data.pkl, distributed by the
Multimodal Transformer (MulT) project. It is a dict with train/valid/test
splits, each holding time-series features for text, audio, and vision plus a
sentiment label. This script averages each modality over time to produce one
vector per utterance, matching what extract_features.py would have produced.

Usage:
    python load_from_pickle.py --pickle /path/to/mosei_senti_data.pkl
"""
import argparse
import pickle
import numpy as np
import torch


# The pickle uses different key spellings across versions; try each in order.
TEXT_KEYS = ("text", "language", "words", "glove")
AUDIO_KEYS = ("audio", "acoustic", "covarep")
VIDEO_KEYS = ("vision", "video", "visual", "facet")
LABEL_KEYS = ("labels", "label", "y")


def pick(split, candidates):
    for k in candidates:
        if k in split:
            return split[k]
    raise KeyError(f"None of {candidates} found. Available keys: {list(split.keys())}")


def to_vector(seq):
    """Average a (time, dim) sequence into a (dim,) vector. Pass through if
    already 1-D.

    COVAREP audio features contain inf and NaN on unvoiced frames, so any
    non-finite value is set to zero before averaging. The mean is taken in
    float64 to avoid overflow, then cast back to float32."""
    arr = np.asarray(seq, dtype=np.float32)
    arr[~np.isfinite(arr)] = 0.0
    if arr.ndim == 1:
        return arr
    if arr.ndim >= 2:
        arr = arr.reshape(-1, arr.shape[-1])
    return arr.mean(axis=0, dtype=np.float64).astype(np.float32)


def normalize(samples):
    """Z-score each feature within each modality across the whole set.

    This puts text, audio, and video on a common scale (they arrive with very
    different ranges) and centers each feature at zero, which also makes the
    modality-dropout step cleaner: a zeroed modality then equals its mean value
    rather than an arbitrary offset.

    Statistics are computed over all utterances. For a course project this
    pooled estimate is fine; a stricter setup would fit the statistics on the
    training split only."""
    for mod in ("text", "audio", "video"):
        X = np.stack([s[mod] for s in samples])
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std < 1e-6] = 1.0  # leave constant features untouched
        for s in samples:
            s[mod] = ((s[mod] - mean) / std).astype(np.float32)


def scalar_label(lbl):
    return float(np.asarray(lbl, dtype=np.float32).reshape(-1)[0])


def main(pickle_path):
    with open(pickle_path, "rb") as f:
        data = pickle.load(f)

    # Expected: a dict of splits. If it is already a flat dict of modalities,
    # wrap it so the loop below still works.
    if all(k in data for k in ("text",) ) and "train" not in data:
        splits = {"all": data}
    else:
        splits = {k: data[k] for k in data if k in ("train", "valid", "test", "dev")}
        if not splits:
            splits = data  # last resort: treat top-level keys as splits

    samples = []
    for split_name, split in splits.items():
        text = pick(split, TEXT_KEYS)
        audio = pick(split, AUDIO_KEYS)
        video = pick(split, VIDEO_KEYS)
        labels = pick(split, LABEL_KEYS)

        n = len(labels)
        for i in range(n):
            t = to_vector(text[i])
            a = to_vector(audio[i])
            v = to_vector(video[i])
            if not (np.isfinite(t).all() and np.isfinite(a).all() and np.isfinite(v).all()):
                continue
            samples.append(
                {
                    "text": t.astype(np.float32),
                    "audio": a.astype(np.float32),
                    "video": v.astype(np.float32),
                    "label": scalar_label(labels[i]),
                }
            )
        print(f"  {split_name}: {n} utterances")

    if not samples:
        raise RuntimeError("No samples built. Check the pickle structure.")

    print("Normalizing features (per-modality z-score)...")
    normalize(samples)

    dims = {
        "text": int(samples[0]["text"].shape[0]),
        "audio": int(samples[0]["audio"].shape[0]),
        "video": int(samples[0]["video"].shape[0]),
    }

    print(f"\nTotal: {len(samples)} utterances. Dimensions: {dims}")
    torch.save({"samples": samples, "dims": dims}, "mosei_features.pt")
    print("Saved mosei_features.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pickle",
        required=True,
        help="Path to mosei_senti_data.pkl (or mosei_raw.pkl).",
    )
    args = parser.parse_args()
    main(args.pickle)
