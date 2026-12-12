"""
eval_utils.py — Owned by: PERSON 1 (Data & Evaluation Lead)

Provides the unified evaluation, JSON export, and plotting contract
used by Experiments 1, 2, 3, and 4.
"""
import os
import json
import random
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import config


def set_all_seeds(seed=config.SEED):
    """Ensure reproducible results across NumPy, Python, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def compute_metrics(y_true, y_pred):
    """Compute all required multi-class metrics from the project specification."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def plot_training_curves(history_dict, exp_name, save_path):
    """
    [PERSON 1 — TODO 5]
    Plot side-by-side Training & Validation Loss and Accuracy curves and save to save_path.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history_dict.get("loss", []), label="Train Loss")
    axes[0].plot(history_dict.get("val_loss", []), label="Val Loss")
    axes[0].set_title(f"{exp_name} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history_dict.get("accuracy", []), label="Train Accuracy")
    axes[1].plot(history_dict.get("val_accuracy", []), label="Val Accuracy")
    axes[1].set_title(f"{exp_name} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # TODO (Person 1): Enhance styling, highlight best epoch, and match report theme.
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, exp_name, save_path):
    """
    [PERSON 1 — TODO 6]
    Plot labeled Confusion Matrix heatmap using config.CLASS_NAMES and save to save_path.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=config.CLASS_NAMES,
        yticklabels=config.CLASS_NAMES,
    )
    plt.title(f"{exp_name} — Confusion Matrix")
    plt.xlabel("Predicted Activity")
    plt.ylabel("Actual Activity")
    # TODO (Person 1): Optionally add normalized (%) confusion matrix subplot.
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def evaluate_and_save(model, history, X_test, y_test, exp_id: str, exp_name: str):
    """
    Unified evaluation function called at the end of every experiment script.
    Saves:
        - results/{exp_id}_results.json
        - results/{exp_id}_curves.png
        - results/{exp_id}_cm.png
    """
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    y_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    metrics = compute_metrics(y_test, y_pred)
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    payload = {
        "exp_id": exp_id,
        "exp_name": exp_name,
        "is_dummy_data": config.USE_DUMMY_DATA,
        "num_params": int(model.count_params()),
        "metrics": metrics,
        "history": history_dict,
        "y_true": y_test.tolist(),
        "y_pred": y_pred.tolist(),
    }

    json_path = os.path.join(config.RESULTS_DIR, f"{exp_id}_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plot_training_curves(
        history_dict,
        exp_name,
        os.path.join(config.RESULTS_DIR, f"{exp_id}_curves.png"),
    )
    plot_confusion_matrix(
        y_test,
        y_pred,
        exp_name,
        os.path.join(config.RESULTS_DIR, f"{exp_id}_cm.png"),
    )

    print(f"\n========== {exp_name} ({exp_id}) ==========")
    print(f"Parameters : {payload['num_params']:,}")
    print(f"Accuracy   : {metrics['accuracy']:.4f}")
    print(f"Precision  : {metrics['precision_macro']:.4f}")
    print(f"Recall     : {metrics['recall_macro']:.4f}")
    print(f"Macro F1   : {metrics['macro_f1']:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=config.CLASS_NAMES, zero_division=0))
    print(f"[SAVED] {json_path}")

    return payload
