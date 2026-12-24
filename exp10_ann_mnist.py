import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

SEED = 42
tf.keras.utils.set_random_seed(SEED)


def make_callbacks(patience=5):
    """Stop when validation loss stops improving."""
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
    """Plot training and validation accuracy and loss."""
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


def load_mnist():
    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.mnist.load_data()
    )

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    print(f"Feature matrix (x_train): {x_train.shape}")
    print(f"Target matrix (y_train): {y_train.shape}")

    return (x_train, y_train), (x_test, y_test)


def build_ann():
    model = models.Sequential([
        layers.Input(shape=(28, 28)),
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def run_ann():
    print("\n--- Running Experiment 10: ANN (MNIST Dataset) ---")

    (x_train, y_train), (x_test, y_test) = load_mnist()

    model = build_ann()
    model.summary()

    history = model.fit(
        x_train,
        y_train,
        epochs=30,
        batch_size=128,
        validation_split=0.1,
        callbacks=make_callbacks(4)
    )

    evaluate(model, x_test, y_test, "ANN (MNIST)")
    plot_history(history, "ANN - MNIST")


run_ann()
