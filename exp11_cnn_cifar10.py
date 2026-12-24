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


def load_cifar10():
    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.cifar10.load_data()
    )

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    return (x_train, y_train.ravel()), (x_test, y_test.ravel())


def conv_block(x, filters, dropout):
    for _ in range(2):
        x = layers.Conv2D(
            filters, (3, 3), padding="same", use_bias=False
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D((2, 2))(x)
    return layers.Dropout(dropout)(x)


def build_cnn():
    inputs = layers.Input(shape=(32, 32, 3))

    # Data augmentation (active only during training)
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomTranslation(0.1, 0.1)(x)
    x = layers.RandomZoom(0.1)(x)

    x = conv_block(x, 32, 0.2)
    x = conv_block(x, 64, 0.3)
    x = conv_block(x, 128, 0.4)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(10, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def run_cnn():
    print("\n--- Running Experiment 11: CNN (CIFAR-10 Dataset) ---")

    (x_train, y_train), (x_test, y_test) = load_cifar10()

    print("Training images:", x_train.shape)
    print("Testing images:", x_test.shape)

    model = build_cnn()
    print("\nModel Summary:")
    model.summary()

    history = model.fit(
        x_train,
        y_train,
        epochs=60,
        batch_size=64,
        validation_split=0.1,
        callbacks=make_callbacks(8)
    )

    evaluate(model, x_test, y_test, "CNN (CIFAR-10)")
    plot_history(history, "CNN - CIFAR-10")


run_cnn()
