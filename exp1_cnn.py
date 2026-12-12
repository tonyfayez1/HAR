"""
exp1_cnn.py — Owned by: PERSON 2
Experiment 1: 1D-CNN Baseline Model

Your Tasks (Person 2):
1. Design and refine the 1D-CNN architecture in build_cnn_model().
2. Tune kernel size, number of filters, pooling, and dropout using VALIDATION set only.
3. Run the script to generate results/exp1_results.json and plots.
4. Write the justification for CNN layers + error analysis of Exp 1 for the Proposal/Report.
"""
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

import config
from data_pipeline import get_data
from eval_utils import set_all_seeds, evaluate_and_save


def build_cnn_model(input_shape=(config.N_TIMESTEPS, config.N_FEATURES), num_classes=config.N_CLASSES):
    """
    [PERSON 2 — TODO]
    Design your 1D-CNN Baseline here.
    Starter skeleton is provided so you can run & test immediately — customize and justify every layer!
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # TODO: Experiment with number of Conv1D layers, filters (e.g., 32/64/128), and kernel_size (3/5/7)
        layers.Conv1D(filters=64, kernel_size=3, activation="relu", padding="same"),
        layers.MaxPooling1D(pool_size=2),

        layers.Conv1D(filters=128, kernel_size=3, activation="relu", padding="same"),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.3),

        # GlobalAveragePooling1D or Flatten -> Dense
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ], name="Exp1_1D_CNN_Baseline")

    model.compile(
        optimizer=optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_experiment():
    set_all_seeds(config.SEED)
    X_train, y_train, X_val, y_val, X_test, y_test = get_data()

    model = build_cnn_model()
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
        exp_id="exp1",
        exp_name="Experiment 1: 1D-CNN Baseline",
    )


if __name__ == "__main__":
    run_experiment()
