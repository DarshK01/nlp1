import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

SEED = 42
tf.keras.utils.set_random_seed(SEED)


def make_callbacks(patience=5):
    return [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, patience // 2),
            min_lr=1e-5
        )
    ]


def evaluate(model, x_test, y_test, name):
    test_loss, test_acc = model.evaluate(
        x_test, y_test, verbose=0
    )
    print(
        f"\n{name} -> Test loss: {test_loss:.4f} | "
        f"Test accuracy: {test_acc:.4f} "
        f"({test_acc * 100:.2f}%)"
    )
    return test_loss, test_acc


def plot_history(history, title):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    for a, metric, label in zip(
        ax, ["accuracy", "loss"], ["Accuracy", "Loss"]
    ):
        a.plot(history.history[metric], label=f"Training {label}")
        a.plot(
            history.history[f"val_{metric}"],
            label=f"Validation {label}"
        )
        a.set_title(f"Training and Validation {label}")
        a.set_xlabel("Epochs")
        a.set_ylabel(label)
        a.legend()
        a.grid(True)

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


VOCAB_SIZE = 10000
MAX_LEN = 200


def load_imdb():
    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.imdb.load_data(num_words=VOCAB_SIZE)
    )

    print(f"Train samples: {len(x_train)}")
    print(f"Test samples: {len(x_test)}")

    x_train = tf.keras.utils.pad_sequences(
        x_train, maxlen=MAX_LEN
    )
    x_test = tf.keras.utils.pad_sequences(
        x_test, maxlen=MAX_LEN
    )

    return (x_train, y_train), (x_test, y_test)


def build_rnn():
    model = models.Sequential([
        layers.Input(shape=(MAX_LEN,)),
        layers.Embedding(VOCAB_SIZE, 128),
        layers.Bidirectional(layers.LSTM(64)),
        layers.Dropout(0.4),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


def run_rnn():
    print(
        "\n--- Running Experiment 12: RNN "
        "(IMDB Movie Reviews Dataset) ---"
    )

    (x_train, y_train), (x_test, y_test) = load_imdb()

    model = build_rnn()
    model.summary()

    history = model.fit(
        x_train,
        y_train,
        epochs=10,
        batch_size=64,
        validation_split=0.2,
        callbacks=make_callbacks(2)
    )

    evaluate(model, x_test, y_test, "RNN (IMDB)")
    plot_history(history, "RNN (BiLSTM) - IMDB")


run_rnn()
