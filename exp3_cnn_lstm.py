"""
exp3_cnn_lstm.py — Owned by: PERSON 4
Experiment 3: Proposed Team CNN-LSTM Architecture

Your Tasks (Person 4):
1. Design and implement the team's custom CNN-LSTM architecture in build_cnn_lstm_model().
2. Draw the clear Block Diagram matching every layer and tensor shape (128 -> 64 -> ... -> 6).
3. Run the script to generate results/exp3_results.json and plots.
4. Write full architectural justifications (filters, kernel size, pooling, LSTM units, dropout) for the Proposal.
"""
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

import config
from data_pipeline import get_data
from eval_utils import set_all_seeds, evaluate_and_save


def build_cnn_lstm_model(input_shape=(config.N_TIMESTEPS, config.N_FEATURES), num_classes=config.N_CLASSES):
    """
    [PERSON 4 — TODO]
    Design the team's Proposed CNN-LSTM model here.
    Idea:
      - Conv1D blocks extract local temporal/sensor motifs and downsample sequence length (128 -> 64).
      - LSTM learns longer-range sequential dependencies over the extracted feature sequence.
      - Dense + Softmax performs 6-class classification.
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # --- Spatial/Local Feature Extraction (CNN) ---
        layers.Conv1D(filters=64, kernel_size=3, activation="relu", padding="same"),
        layers.Conv1D(filters=128, kernel_size=3, activation="relu", padding="same"),
        layers.MaxPooling1D(pool_size=2),   # Sequence length: 128 -> 64
        layers.Dropout(0.3),

        # --- Temporal Sequence Learning (LSTM) ---
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.3),

        # --- Classification Head ---
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ], name="Exp3_Proposed_CNN_LSTM")

    model.compile(
        optimizer=optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_experiment():
    set_all_seeds(config.SEED)
    X_train, y_train, X_val, y_val, X_test, y_test = get_data()

    model = build_cnn_lstm_model()
    model.summary()

    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=[early_stop],
        verbose=1,
    )

    return evaluate_and_save(
        model=model,
        history=history,
        X_test=X_test,
        y_test=y_test,
        exp_id="exp3",
        exp_name="Experiment 3: Proposed CNN-LSTM",
    )


if __name__ == "__main__":
    run_experiment()
