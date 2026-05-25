from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight


IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_HEAD = 10
EPOCHS_FINE_TUNE = 18
DATASET_PATH = Path("dataset")
OUTPUT_MODEL = Path("skin_cancer_model2.keras")

# Keep this aligned with the dataset folders so label indices stay stable.
CLASS_NAMES = [
    "actinic_keratosis",
    "basal_cell_carcinoma",
    "benign_keratosis",
    "dermatofibroma",
    "melanoma",
    "nevus",
    "vascular",
]


def build_datasets():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=0.2,
        subset="training",
        seed=42,
        class_names=CLASS_NAMES,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=0.2,
        subset="validation",
        seed=42,
        class_names=CLASS_NAMES,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )

    return train_ds, val_ds


def compute_class_weights(train_ds: tf.data.Dataset) -> dict[int, float]:
    labels = np.concatenate([batch_labels.numpy() for _, batch_labels in train_ds], axis=0)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASS_NAMES)),
        y=labels,
    )
    return {index: float(weight) for index, weight in enumerate(weights)}


def prepare_dataset(dataset: tf.data.Dataset, augment: bool) -> tf.data.Dataset:
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.12),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomTranslation(0.05, 0.05),
            tf.keras.layers.RandomContrast(0.10),
        ],
        name="augmentation",
    )

    def _augment(image, label):
        image = tf.cast(image, tf.float32)
        if augment:
            image = augmentation(image, training=True)
        return image, label

    autotune = tf.data.AUTOTUNE
    if augment:
        return dataset.shuffle(1024).map(_augment, num_parallel_calls=autotune).prefetch(autotune)
    return dataset.map(_augment, num_parallel_calls=autotune).cache().prefetch(autotune)


def build_model() -> tuple[tf.keras.Model, tf.keras.Model]:
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.applications.efficientnet_v2.preprocess_input(inputs)

    base_model = tf.keras.applications.EfficientNetV2B0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="skin_cancer_classifier")
    return model, base_model


def make_callbacks(output_path: Path, patience: int) -> list[tf.keras.callbacks.Callback]:
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_path),
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=False,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=patience,
            mode="max",
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.4,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_PATH}")

    train_ds_raw, val_ds_raw = build_datasets()
    class_weights = compute_class_weights(train_ds_raw)

    print("\nClass weights:")
    for index, name in enumerate(CLASS_NAMES):
        print(f"{name:24s} -> {class_weights[index]:.4f}")

    train_ds = prepare_dataset(train_ds_raw, augment=True)
    val_ds = prepare_dataset(val_ds_raw, augment=False)

    model, base_model = build_model()
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(label_smoothing=0.05)

    print("\nPhase 1: train the classification head")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_HEAD,
        class_weight=class_weights,
        callbacks=make_callbacks(OUTPUT_MODEL, patience=4),
    )

    print("\nPhase 2: fine-tune the top layers")
    base_model.trainable = True
    freeze_until = int(len(base_model.layers) * 0.70)
    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINE_TUNE,
        class_weight=class_weights,
        callbacks=make_callbacks(OUTPUT_MODEL, patience=5),
    )

    model.save(OUTPUT_MODEL)
    print(f"\nTraining complete. Saved best model to: {OUTPUT_MODEL}")


if __name__ == "__main__":
    main()