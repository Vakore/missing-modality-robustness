"""
Step 1: Download CMU-MOSEI high-level features and labels.

Downloads COVAREP (audio), FACET 4.2 (video), GloVe word vectors (text),
and the sentiment/emotion labels as .csd files into the data directory.

The CMU Multimodal SDK hosts these files. Download links occasionally go
stale on CMU's side; if a download fails, see the troubleshooting section
in README.md for the pre-aligned pickle fallback.
"""
import os
from mmsdk import mmdatasdk as md

DATA_DIR = "mosei_data"


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    # High-level (pre-extracted) feature sets and labels
    print("Downloading high-level features (COVAREP, FACET, GloVe)...")
    md.mmdataset(md.cmu_mosei.highlevel, DATA_DIR)

    print("Downloading labels...")
    md.mmdataset(md.cmu_mosei.labels, DATA_DIR)

    print("\nDone. Files in", DATA_DIR + ":")
    for f in sorted(os.listdir(DATA_DIR)):
        print("  ", f)


if __name__ == "__main__":
    main()
