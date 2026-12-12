"""
data_pipeline.py — Owned by: PERSON 1 (Data & Evaluation Lead)

Contract:
    get_data() MUST return:
        X_train, y_train, X_val, y_val, X_test, y_test
    Shapes & Types:
        X_* : np.ndarray of shape (N, 128, 9), dtype=np.float32
        y_* : np.ndarray of shape (N,), dtype=np.int32, values in {0, 1, 2, 3, 4, 5}
"""
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
import config


def load_dummy_data():
    """
    Generates synthetic 3D time-series data matching the exact UCI HAR contract.
    Allows Persons 2, 3, 4, and 5 to build and test their models from Day 1!
    """
    rng = np.random.default_rng(config.SEED)
    n_train, n_val, n_test = 300, 90, 90

    X_train = rng.normal(0, 1, size=(n_train, config.N_TIMESTEPS, config.N_FEATURES)).astype(np.float32)
    y_train = rng.integers(0, config.N_CLASSES, size=(n_train,), dtype=np.int32)

    X_val = rng.normal(0, 1, size=(n_val, config.N_TIMESTEPS, config.N_FEATURES)).astype(np.float32)
    y_val = rng.integers(0, config.N_CLASSES, size=(n_val,), dtype=np.int32)

    X_test = rng.normal(0, 1, size=(n_test, config.N_TIMESTEPS, config.N_FEATURES)).astype(np.float32)
    y_test = rng.integers(0, config.N_CLASSES, size=(n_test,), dtype=np.int32)

    print("[INFO] Loaded DUMMY data for development/testing.")
    print(f"       Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    return X_train, y_train, X_val, y_val, X_test, y_test


def load_inertial_signals(split: str):
    """
    [PERSON 1 — TODO 1]
    Load the 9 raw Inertial Signals files for 'train' or 'test', plus labels and subject IDs.

    Hints:
    - Signal path: os.path.join(config.DATASET_DIR, split, "Inertial Signals", f"{sig}_{split}.txt")
    - Stack the 9 arrays of shape (N, 128) along axis=-1 -> shape (N, 128, 9)
    - Load y from f"y_{split}.txt" and SUBTRACT 1 so labels are 0..5 instead of 1..6!
    - Load subjects from f"subject_{split}.txt" -> shape (N,)
    """
    # TODO: Implement real loading logic here
    raise NotImplementedError("Person 1: Implement load_inertial_signals()")


def subject_based_split(X_full, y_full, subjects):
    """
    [PERSON 1 — TODO 2]
    Split training data into Train and Validation sets strictly by subject IDs
    listed in config.VAL_SUBJECTS to prevent Data Leakage.

    Hints:
    - val_mask = np.isin(subjects, config.VAL_SUBJECTS)
    - train_mask = ~val_mask
    - Verify zero overlap: assert len(set(subjects[train_mask]) & set(subjects[val_mask])) == 0
    """
    # TODO: Implement subject-based split here
    raise NotImplementedError("Person 1: Implement subject_based_split()")


def normalize_3d_channels(X_train, X_val, X_test):
    """
    [PERSON 1 — TODO 3]
    Fit StandardScaler PER CHANNEL on X_train ONLY, then transform X_train, X_val, and X_test.

    Hints (No Data Leakage!):
    - Reshape X_train from (N, 128, 9) -> (-1, 9), call scaler.fit_transform(), reshape back.
    - Reshape X_val and X_test -> (-1, 9), call scaler.transform() ONLY, reshape back.
    - Cast outputs to np.float32.
    """
    # TODO: Implement leakage-free 3D channel scaling here
    raise NotImplementedError("Person 1: Implement normalize_3d_channels()")


def run_eda(X_train, y_train):
    """
    [PERSON 1 — TODO 4]
    Exploratory Data Analysis:
    - Plot class distribution bar chart for the 6 activities.
    - Plot sample 9-channel time-series waveforms for at least 2 activities (e.g., Walking vs Sitting).
    - Save figures to config.RESULTS_DIR (e.g., results/eda_class_dist.png).
    """
    # TODO: Implement EDA plots here
    pass


def get_data(use_dummy=None):
    """
    Unified entry point called by exp1, exp2, exp3, and exp4.
    """
    if use_dummy is None:
        use_dummy = config.USE_DUMMY_DATA

    if use_dummy:
        return load_dummy_data()

    X_train_full, y_train_full, subjects_train = load_inertial_signals("train")
    X_test, y_test, _ = load_inertial_signals("test")

    X_train, y_train, X_val, y_val = subject_based_split(
        X_train_full, y_train_full, subjects_train
    )
    X_train, X_val, X_test = normalize_3d_channels(X_train, X_val, X_test)

    print("[INFO] Loaded REAL UCI HAR Inertial Signals data (Leakage-Free).")
    print(f"       Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    return X_train, y_train, X_val, y_val, X_test, y_test


if __name__ == "__main__":
    X_tr, y_tr, X_va, y_va, X_te, y_te = get_data()
    print("Data pipeline self-test passed!")
