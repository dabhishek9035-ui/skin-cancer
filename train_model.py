import tensorflow as tf
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

# ── CONFIG ─────────────────────────────────────────────────────────────────────
IMG_SIZE      = 224
BATCH_SIZE    = 32
EPOCHS_PHASE1 = 12
EPOCHS_PHASE2 = 25

DATASET_PATH = "dataset"

CLASS_NAMES = [
    "actinic_keratoses",
    "basal_cell_carcinoma",
    "benign_keratosis",
    "dermatofibroma",
    "melanoma",
    "nevus",
    "vascular",
]

# ── LOAD DATA ──────────────────────────────────────────────────────────────────
train_ds_raw = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
)

# ── CLASS WEIGHTS (FIXED VERSION) ─────────────────────────────────────────────
y_train = np.concatenate([y for _, y in train_ds_raw], axis=0)

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASS_NAMES)),
    y=y_train,
)

# 🔥 REMOVE aggressive manual bias (this caused melanoma obsession earlier)
class_weight_dict = dict(enumerate(class_weights_array))

print("\nClass weights:")
for i, name in enumerate(CLASS_NAMES):
    print(f"{name:30s} → {class_weight_dict[i]:.4f}")

# ── DATA AUGMENTATION (STRONG BUT SAFE) ────────────────────────────────────────
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1),
], name="augmentation")

def augment(image, label):
    image = tf.cast(image, tf.float32)
    image = data_augmentation(image, training=True)
    return image, label

AUTOTUNE = tf.data.AUTOTUNE

train_ds = (
    train_ds_raw
    .cache()
    .map(augment, num_parallel_calls=AUTOTUNE)
    .shuffle(1000)
    .prefetch(AUTOTUNE)
)

val_ds = val_ds.cache().prefetch(AUTOTUNE)

# ── MODEL ──────────────────────────────────────────────────────────────────────
def build_model():
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    x = tf.keras.applications.efficientnet.preprocess_input(inputs)

    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )

    base_model.trainable = False

    x = base_model(x, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.Dense(512, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)

    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)

    return tf.keras.Model(inputs, outputs)

model = build_model()
base_model = model.get_layer("efficientnetb0")

# ── LOSS (KEY UPGRADE) ─────────────────────────────────────────────────────────

# 🔥 Label smoothing prevents overconfidence (fixes 100% predictions)
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(label_smoothing=0.1)

# OPTIONAL: Use focal loss instead if imbalance is still bad
# def focal_loss(gamma=2.0, alpha=0.25):
#     def loss(y_true, y_pred):
#         y_true = tf.cast(y_true, tf.int32)
#         y_true = tf.one_hot(y_true, depth=len(CLASS_NAMES))
#         pt = tf.reduce_sum(y_true * y_pred, axis=-1)
#         return -alpha * (1 - pt)**gamma * tf.math.log(pt + 1e-8)
#     return loss
# loss_fn = focal_loss()

# ── PHASE 1 ────────────────────────────────────────────────────────────────────
print("\n🔥 Phase 1 — Training head\n")

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=loss_fn,
    metrics=["accuracy"],
)

callbacks_phase1 = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint("best_phase1.keras", save_best_only=True),
    tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5),
]

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_PHASE1,
    class_weight=class_weight_dict,
    callbacks=callbacks_phase1,
)

# ── PHASE 2 (SMART FINETUNING) ────────────────────────────────────────────────
print("\n🔥 Phase 2 — Fine-tuning\n")

base_model.trainable = True

freeze_until = int(len(base_model.layers) * 0.75)
for layer in base_model.layers[:freeze_until]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss=loss_fn,
    metrics=["accuracy"],
)

callbacks_phase2 = [
    tf.keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint("best_model.keras", save_best_only=True),
    tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.3),
]

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_PHASE2,
    class_weight=class_weight_dict,
    callbacks=callbacks_phase2,
)

# ── SAVE ───────────────────────────────────────────────────────────────────────
model.save("skin_cancer_model.keras")
print("\n✅ Training complete — model saved")