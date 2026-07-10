import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing import image as kimage

DATA_DIR = "Indian-Traffic Sign-Dataset/Images"  
IMG_SIZE = (64, 64)
BATCH_SIZE = 64
SEED = 123
EPOCHS = 30
AUTOTUNE = tf.data.AUTOTUNE
BEST_MODEL_PATH = "traffic_signs_best.h5"
FINAL_MODEL_PATH = "traffic_signs_final.h5"

parser = argparse.ArgumentParser(description="Traffic Sign Classifier")
parser.add_argument("--image", type=str, default=None, help="Optional image to classify")
parser.add_argument("--predict-only", action="store_true", help="Skip training, only predict using a saved model")
parser.add_argument("--model", type=str, default=BEST_MODEL_PATH, help="Path to saved model for --predict-only")
args = parser.parse_args()

def get_class_folders(data_dir):
    entries = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    entries.sort()
    return entries

classes = get_class_folders(DATA_DIR)
num_classes = len(classes)
print("Detected classes:", num_classes)
print(classes[:10])
CLASS_NAMES = classes

def infer_single_image(model_path, img_path):
    print(f"Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path)
    img = kimage.load_img(img_path, target_size=IMG_SIZE)
    arr = kimage.img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr)
    idx = int(np.argmax(preds[0]))
    prob = float(np.max(preds[0]))
    print("Predicted:", CLASS_NAMES[idx])
    print("Probability:", f"{prob:.4f}")

if args.predict_only:
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")
    if args.image is None:
        raise SystemExit("Please provide --image <path> with --predict-only")
    infer_single_image(args.model, args.image)
    raise SystemExit(0)

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
)
val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
)


def prepare(ds, shuffle=False):
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y), num_parallel_calls=AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(1024, seed=SEED)
    return ds.cache().prefetch(buffer_size=AUTOTUNE)

train_ds = prepare(train_ds, shuffle=True)
val_ds = prepare(val_ds, shuffle=False)

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.08),
], name="data_augmentation")

def build_model(input_shape=(*IMG_SIZE, 3), num_classes=num_classes):
    inp = layers.Input(shape=input_shape)
    x = data_augmentation(inp)

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D()(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)

    out = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs=inp, outputs=out, name="traffic_sign_cnn")
    return model

model = build_model()
model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

cb_early = callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
cb_reduce = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1)
cb_ckpt = callbacks.ModelCheckpoint(BEST_MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[cb_early, cb_reduce, cb_ckpt],
)

model.save(FINAL_MODEL_PATH)
print(f"Saved best model to: {BEST_MODEL_PATH}")
print(f"Saved final model to: {FINAL_MODEL_PATH}")

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.legend()
plt.title('Loss')

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.legend()
plt.title('Accuracy')
plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
print("Saved plot: training_curves.png")

val_images = []
val_labels = []
for batch_images, batch_labels in val_ds.unbatch().batch(1024):
    val_images.append(batch_images.numpy())
    val_labels.append(batch_labels.numpy())
val_images = np.concatenate(val_images, axis=0)
val_labels = np.concatenate(val_labels, axis=0)
val_preds = model.predict(val_images, batch_size=128)
y_true = np.argmax(val_labels, axis=1)
y_pred = np.argmax(val_preds, axis=1)

print("Classification report:")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

cm = confusion_matrix(y_true, y_pred)

def plot_confusion_matrix(cm, classes, normalize=True, title='Confusion matrix'):
    if normalize:
        cm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-12)
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', aspect='auto')
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=90)
    plt.yticks(tick_marks, classes)
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')

plot_confusion_matrix(cm, CLASS_NAMES, normalize=True)
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches='tight')
print("Saved plot: confusion_matrix.png")

if args.image is not None:
    infer_single_image(FINAL_MODEL_PATH, args.image)
