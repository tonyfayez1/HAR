"""
config.py — Shared Interface Contract for All 5 Team Members.
DO NOT change keys/shapes without agreeing as a team.
"""
import os

# ==========================================================
# 1. SWITCH BETWEEN DUMMY DATA (Day 1) AND REAL UCI HAR DATA
# ==========================================================
# Keep True until Person 1 finishes data_pipeline.py and verifies real data!
USE_DUMMY_DATA = True

# Path to extracted UCI HAR Dataset folder (contains train/ and test/)
DATASET_DIR = os.path.join("data", "UCI HAR Dataset")
RESULTS_DIR = "results"

# ==========================================================
# 2. FIXED DATA & SPLIT CONTRACT
# ==========================================================
SEED = 42
N_TIMESTEPS = 128
N_FEATURES = 9          # 9 Inertial Signal channels (Acc + Gyro)
N_CLASSES = 6

CLASS_NAMES = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying",
]

# 9 raw sensor files inside Inertial Signals/ (exact order)
SIGNAL_FILES = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]

# Subject-based validation split (out of the 21 subjects in UCI train/)
# Prevents data leakage from overlapping windows of the same person!
VAL_SUBJECTS = [1, 3, 5, 6]

# ==========================================================
# 3. SHARED TRAINING HYPERPARAMETERS (For Fair Comparison)
# ==========================================================
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 6
