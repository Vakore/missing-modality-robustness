"""
Step 2: Align modalities and extract one fixed-length vector per utterance.

This aligns audio and video to the word timeline, then aligns everything to
the label segments, then averages each modality over time to produce a single
vector per utterance per modality. The result is cached to mosei_features.pt
so that training never has to touch the SDK again.

Run after download_mosei.py.
"""
import os
import numpy as np
import torch
from mmsdk import mmdatasdk as md

DATA_DIR = "mosei_data"
OUT_FILE = "mosei_features.pt"

# File names as produced by download_mosei.py
WORDS = os.path.join(DATA_DIR, "CMU_MOSEI_TimestampedWordVectors.csd")
COVAREP = os.path.join(DATA_DIR, "CMU_MOSEI_COVAREP.csd")
FACET = os.path.join(DATA_DIR, "CMU_MOSEI_VisualFacet42.csd")
LABELS = os.path.join(DATA_DIR, "CMU_MOSEI_Labels.csd")


def avg(intervals, features):
    """Collapse a set of frames into their average vector."""
    return np.average(features, axis=0)


def main():
    recipe = {
        "words": WORDS,
        "covarep": COVAREP,
        "facet": FACET,
    }

    print("Loading computational sequences...")
    dataset = md.mmdataset(recipe)

    print("Aligning audio and video to the word timeline...")
    dataset.align("words", collapse_functions=[avg])

    print("Adding labels and aligning to label segments...")
    dataset.add_computational_sequences({"labels": LABELS}, destination=None)
    dataset.align("labels")

    print("Extracting per-utterance vectors...")
    samples = []
    skipped = 0

    for seg_id in dataset["labels"].keys():
        try:
            text_seq = dataset["words"][seg_id]["features"]
            audio_seq = dataset["covarep"][seg_id]["features"]
            video_seq = dataset["facet"][seg_id]["features"]
            label_seq = dataset["labels"][seg_id]["features"]

            text_vec = np.nan_to_num(np.mean(text_seq, axis=0)).astype(np.float32)
            audio_vec = np.nan_to_num(np.mean(audio_seq, axis=0)).astype(np.float32)
            video_vec = np.nan_to_num(np.mean(video_seq, axis=0)).astype(np.float32)

            # MOSEI label features: first column is the sentiment score in [-3, 3]
            label = float(np.array(label_seq).reshape(-1)[0])

            samples.append(
                {
                    "text": text_vec,
                    "audio": audio_vec,
                    "video": video_vec,
                    "label": label,
                }
            )
        except (KeyError, IndexError, ValueError):
            skipped += 1
            continue

    if not samples:
        raise RuntimeError(
            "No samples extracted. The alignment likely failed. "
            "See the troubleshooting section in README.md."
        )

    dims = {
        "text": int(samples[0]["text"].shape[0]),
        "audio": int(samples[0]["audio"].shape[0]),
        "video": int(samples[0]["video"].shape[0]),
    }

    print(f"\nExtracted {len(samples)} utterances (skipped {skipped}).")
    print("Feature dimensions:", dims)

    torch.save({"samples": samples, "dims": dims}, OUT_FILE)
    print("Saved to", OUT_FILE)


if __name__ == "__main__":
    main()
