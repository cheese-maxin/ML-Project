import csv
import json
import os
from pathlib import Path

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
import requests
import tensorflow as tf

try:
    import tf_keras as keras
    tf.keras = keras
except ImportError:
    from tensorflow import keras

from sklearn.metrics import classification_report


DATA_DIR = Path("datasets") / "sign_language_mnist"
MODEL_PATH = Path("asl_mnist_model.h5")
LABELS_PATH = Path("asl_mnist_labels.json")
REPORT_PATH = Path("asl_mnist_report.txt")
IMAGE_SIZE = 50
NUM_CLASSES = 26
TRAIN_URL = (
    "https://raw.githubusercontent.com/emanbuc/ASL-Recognition-Deep-Learning/"
    "main/datasets/sign-language-mnist/sign_mnist_train/sign_mnist_train.csv"
)
TEST_URL = (
    "https://raw.githubusercontent.com/emanbuc/ASL-Recognition-Deep-Learning/"
    "main/datasets/sign-language-mnist/sign_mnist_test.csv"
)


def download_file(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return

    print(f"Downloading {url}")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)


def load_sign_mnist_csv(path):
    labels = []
    images = []
    with open(path, newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        if header[0].lower() != "label":
            raise ValueError(f"Unexpected CSV header in {path}")

        for row in reader:
            labels.append(int(row[0]))
            pixels = np.array(row[1:], dtype=np.uint8).reshape(28, 28)
            images.append(preprocess_dataset_image(pixels))

    images = np.asarray(images, dtype=np.float32) / 255.0
    images = images.reshape((-1, IMAGE_SIZE, IMAGE_SIZE, 1))
    labels = np.asarray(labels, dtype=np.int32)
    return images, labels


def preprocess_dataset_image(image):
    image = cv2.GaussianBlur(image, (3, 3), 0)
    _, image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return image


def make_model():
    model = keras.models.Sequential([
        keras.layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1)),
        keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dropout(0.35),
        keras.layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_labels():
    labels = {idx: chr(ord("A") + idx) for idx in range(NUM_CLASSES)}
    labels[9] = "J (motion)"
    labels[25] = "Z (motion)"
    with open(LABELS_PATH, "w", encoding="utf-8") as file:
        json.dump(labels, file, indent=2)


def main():
    train_csv = DATA_DIR / "sign_mnist_train.csv"
    test_csv = DATA_DIR / "sign_mnist_test.csv"
    download_file(TRAIN_URL, train_csv)
    download_file(TEST_URL, test_csv)

    x_train, y_train = load_sign_mnist_csv(train_csv)
    x_test, y_test = load_sign_mnist_csv(test_csv)
    print(f"Training samples: {x_train.shape[0]}")
    print(f"Test samples: {x_test.shape[0]}")
    print(f"Labels present: {sorted(set(y_train.tolist()))}")

    model = make_model()
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
        ),
    ]

    model.fit(
        x_train,
        y_train,
        validation_split=0.15,
        epochs=int(os.getenv("ASL_MNIST_EPOCHS", "10")),
        batch_size=int(os.getenv("ASL_MNIST_BATCH_SIZE", "128")),
        callbacks=callbacks,
        verbose=1,
    )
    model.save(str(MODEL_PATH))
    save_labels()

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    predictions = np.argmax(model.predict(x_test, verbose=0), axis=1)
    report = classification_report(y_test, predictions, zero_division=0)
    report_text = (
        f"Test loss: {loss:.4f}\n"
        f"Test accuracy: {accuracy:.4f}\n\n"
        f"{report}\n"
        "Note: Sign Language MNIST excludes dynamic J and Z examples.\n"
    )
    print(report_text)
    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write(report_text)


if __name__ == "__main__":
    main()
