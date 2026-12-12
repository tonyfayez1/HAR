"""
compare_all.py — Owned by: PERSON 5
Part B: Cross-Experiment Comparison Table, Charts, and Error Analysis

Reads results/exp1_results.json .. results/exp4_results.json produced by all team members.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config


EXP_IDS = ["exp1", "exp2", "exp3", "exp4"]


def load_all_results():
    records = []
    raw_data = {}

    for exp_id in EXP_IDS:
        path = os.path.join(config.RESULTS_DIR, f"{exp_id}_results.json")
        if not os.path.exists(path):
            print(f"[WARNING] Missing {path} — skipping for now.")
            continue

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        raw_data[exp_id] = data
        m = data["metrics"]
        records.append({
            "Experiment": data["exp_name"],
            "Params": data["num_params"],
            "Accuracy": round(m["accuracy"], 4),
            "Precision (Macro)": round(m["precision_macro"], 4),
            "Recall (Macro)": round(m["recall_macro"], 4),
            "Macro F1": round(m["macro_f1"], 4),
            "DummyData": data.get("is_dummy_data", None),
        })

    return pd.DataFrame(records), raw_data


def print_top_confusions(raw_data):
    """
    [PERSON 5 — TODO]
    Automatically extract the most frequently confused activity pairs for each model
    to support the Error Analysis section in the final report.
    """
    print("\n========== TOP MISCLASSIFIED PAIRS (ERROR ANALYSIS) ==========")
    for exp_id, data in raw_data.items():
        cm = np.array(data["metrics"]["confusion_matrix"])
        np.fill_diagonal(cm, 0)
        pairs = []
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j] > 0:
                    pairs.append((cm[i, j], config.CLASS_NAMES[i], config.CLASS_NAMES[j]))
        pairs.sort(reverse=True)
        print(f"\n{data['exp_name']}:")
        for count, actual, pred in pairs[:5]:
            print(f"  - Actual: {actual:20s} -> Predicted: {pred:20s} ({count} errors)")


def plot_comparison_bar(df):
    """Save a grouped bar chart comparing Accuracy and Macro F1 across all 4 models."""
    if df.empty:
        return
    ax = df.set_index("Experiment")[["Accuracy", "Precision (Macro)", "Recall (Macro)", "Macro F1"]].plot(
        kind="bar", figsize=(11, 5), rot=15
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Comparison of All 4 HAR Experiments (Test Set)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(config.RESULTS_DIR, "all_experiments_comparison.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[SAVED] {out_path}")


def main():
    df, raw_data = load_all_results()
    if df.empty:
        print("[ERROR] No results JSON files found in results/. Run exp1..exp4 first!")
        return

    print("\n========== FINAL COMPARISON TABLE ==========")
    print(df.to_string(index=False))

    csv_path = os.path.join(config.RESULTS_DIR, "comparison_table.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[SAVED] {csv_path}")

    plot_comparison_bar(df)
    print_top_confusions(raw_data)


if __name__ == "__main__":
    main()
