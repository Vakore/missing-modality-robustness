"""
Optional: generate a fake feature file with the same structure as the real
mosei_features.pt, so you can confirm train/evaluate/plot all run before the
real download finishes. The sentiment label is built with a known dependence
on each modality, so a correctly wired model should learn it and the
missing-modality evaluation should show a sensible pattern.

This is for testing the code path only. Delete mosei_features.pt and run the
real extract_features.py before reporting any results.
"""
import numpy as np
import torch

N = 2000
TEXT_DIM, AUDIO_DIM, VIDEO_DIM = 300, 74, 35
rng = np.random.default_rng(0)


def main():
    samples = []
    # Fixed random projections so the label depends on all three modalities,
    # text most strongly (mirrors MOSEI, where sentiment leans on transcript).
    w_text = rng.normal(0, 1, TEXT_DIM)
    w_audio = rng.normal(0, 1, AUDIO_DIM)
    w_video = rng.normal(0, 1, VIDEO_DIM)

    for _ in range(N):
        text = rng.normal(0, 1, TEXT_DIM).astype(np.float32)
        audio = rng.normal(0, 1, AUDIO_DIM).astype(np.float32)
        video = rng.normal(0, 1, VIDEO_DIM).astype(np.float32)

        score = (
            0.6 * (text @ w_text) / np.sqrt(TEXT_DIM)
            + 0.3 * (audio @ w_audio) / np.sqrt(AUDIO_DIM)
            + 0.1 * (video @ w_video) / np.sqrt(VIDEO_DIM)
        )
        score = float(np.clip(score, -3, 3))

        samples.append({"text": text, "audio": audio, "video": video, "label": score})

    dims = {"text": TEXT_DIM, "audio": AUDIO_DIM, "video": VIDEO_DIM}
    torch.save({"samples": samples, "dims": dims}, "mosei_features.pt")
    print(f"Wrote synthetic mosei_features.pt with {N} samples, dims={dims}")


if __name__ == "__main__":
    main()
