"""
exp2_lstm.py — Owned by: PERSON 3
Experiment 2: LSTM Baseline Model

Your Tasks (Person 3):
1. Design and refine the LSTM Baseline architecture in build_lstm_model().
2. Tune number of LSTM layers, hidden units (e.g., 64 vs 128), dropout, and learning rate on VALIDATION set.
3. Run the script to generate results/exp2_results.json and plots.
4. Write the justification for LSTM choices + error analysis of Exp 2 for the Proposal/Report.
"""
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

import config
from data_pipeline import get_data
from eval_utils import set_all_seeds, evaluate_and_save


def build_lstm_model(input_shape=(config.N_TIMESTEPS, config.N_FEATURES), num_classes=config.N_CLASSES):
    """
    [PERSON 3 — TODO]
    Design your LSTM Baseline here.
    Starter skeleton is provided so you can run & test immediately — customize and justify every layer!
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # TODO: Experiment with 1 vs 2 stacked LSTM layers, units (64/128), and dropout/recurrent_dropout
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.3),

        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.3),

        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ], name="Exp2_LSTM_Baseline")

    model.compile(
        optimizer=optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_experiment():
    set_all_seeds(config.SEED)
    X_train, y_train, X_val, y_val, X_test, y_test = get_data()

    model = build_lstm_model()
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
        exp_id="exp2",
        exp_name="Experiment 2: LSTM Baseline",
    )


if __name__ == "__main__":
    run_experiment()
