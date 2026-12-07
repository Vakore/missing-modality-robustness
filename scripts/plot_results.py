"""
Step 5: Plot the degradation curves.

Reads results.json and produces degradation_curve.png, the main result figure:
mean absolute error for each model across the modality conditions.
"""
import json
import matplotlib

matplotlib.use("Agg")  # safe for headless WSL
import matplotlib.pyplot as plt


def main():
    with open("results.json") as f:
        results = json.load(f)

    conditions = list(next(iter(results.values())).keys())
    x = range(len(conditions))

    fig, ax = plt.subplots(figsize=(8, 5))
    for variant_name, scores in results.items():
        values = [scores[c] for c in conditions]
        ax.plot(x, values, marker="o", label=variant_name)

    ax.set_xticks(list(x))
    ax.set_xticklabels(conditions, rotation=30, ha="right")
    ax.set_ylabel("MAE (lower is better)")
    ax.set_title("Sentiment prediction error under missing modalities")
    ax.legend()
    fig.tight_layout()
    fig.savefig("degradation_curve.png", dpi=150)
    print("Saved degradation_curve.png")


if __name__ == "__main__":
    main()
