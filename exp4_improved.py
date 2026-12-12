"""
exp4_improved.py — Owned by: PERSON 5
Experiment 4: Architecture Improvement over Proposed CNN-LSTM

Your Tasks (Person 5 — Part A):
1. Start from the agreed Exp 3 architecture and apply targeted architectural/training improvements:
   - Example improvements: Bidirectional LSTM, BatchNormalization after Conv1D,
     L2 regularization, multi-scale/larger kernel, and ReduceLROnPlateau.
2. Clearly document WHAT changed vs. Exp 3 and WHY it should improve Macro F1 / generalization.
3. Run the script to generate results/exp4_results.json and plots.
"""
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers, regularizers

import config
from data_pipeline import get_data
from eval_utils import set_all_seeds, evaluate_and_save


def build_improved_model(input_shape=(config.N_TIMESTEPS, config.N_FEATURES), num_classes=config.N_CLASSES):
    """
    [PERSON 5 — TODO]
    Improved version of Exp 3:
      + BatchNormalization after Conv1D for training stability & regularization
      + Bidirectional LSTM to capture forward and backward motion context within each 2.56s window
      + L2 weight decay + ReduceLROnPlateau scheduler
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # Improved CNN Feature Extractor
        layers.Conv1D(filters=64, kernel_size=5, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),

        layers.Conv1D(filters=128, kernel_size=3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.35),

        # Upgraded Sequential Learner: Bidirectional LSTM
        layers.Bidirectional(layers.LSTM(64, return_sequences=False)),
        layers.Dropout(0.35),

        # Classification Head with L2 Regularization
        layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dense(num_classes, activation="softmax"),
    ], name="Exp4_Improved_CNN_BiLSTM")

    model.compile(
        optimizer=optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_experiment():
    set_all_seeds(config.SEED)
    X_train, y_train, X_val, y_val, X_test, y_test = get_data()

    model = build_improved_model()
    model.summary()

    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
    )
    lr_scheduler = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
        verbose=1,
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=[early_stop, lr_scheduler],
        verbose=1,
    )

    return evaluate_and_save(
        model=model,
        history=history,
        X_test=X_test,
        y_test=y_test,
        exp_id="exp4",
        exp_name="Experiment 4: Improved CNN-BiLSTM + BN",
    )


if __name__ == "__main__":
    run_experiment()
