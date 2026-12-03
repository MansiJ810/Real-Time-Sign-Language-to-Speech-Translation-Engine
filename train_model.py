"""
STEP 2 - Train the CNN on the images you collected.
Run:  python train_model.py            (optional: --epochs 40 --batch 32)
Creates: models/sign_model.keras, labels.json, training_history.csv,
         classification_report.csv, confusion_matrix.png, training_curves.png
"""
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import utils  # noqa: F401  (sets TensorFlow log level)
import config
import data_check
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=40)
parser.add_argument("--batch", type=int, default=32)
args = parser.parse_args()

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
config.MODEL_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------ 1. load + check dataset
df, X_all = data_check.load_dataset()
counts = df["label"].value_counts()
if len(counts) < 2:
    raise SystemExit("You need at least 2 different signs (include NOTHING).")
if counts.min() < 30:
    raise SystemExit(f"Sign '{counts.idxmin()}' has only {counts.min()} images. Collect at least 100 per sign.")
data_check.check_dataset(df, X_all)

labels = sorted(str(l) for l in df["label"].unique())
y = df["label"].map({l: i for i, l in enumerate(labels)}).to_numpy(dtype="int64")
X = X_all.astype("float32")[..., None]

X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
print(f"\nTrain {len(X_train)} | Validation {len(X_val)} | Test {len(X_test)}\n")

weights = compute_class_weight("balanced", classes=np.arange(len(labels)), y=y_train)
class_weight = {i: float(w) for i, w in enumerate(weights)}


# ------------------------------------------------------------------ 2. model
def conv_block(x, filters):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    return layers.Dropout(0.10)(x)


inputs = keras.Input(shape=(config.IMG_SIZE, config.IMG_SIZE, 1))
x = layers.Rescaling(1.0 / 255)(inputs)
# Data augmentation (only active during training)
x = layers.RandomRotation(0.05)(x)
x = layers.RandomZoom(0.10)(x)
x = layers.RandomTranslation(0.08, 0.08)(x)
for f in (32, 64, 128):
    x = conv_block(x, f)
x = layers.Flatten()(x)          # keeps WHERE the fingers are (global pooling threw that away)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.30)(x)
outputs = layers.Dense(len(labels), activation="softmax")(x)
model = keras.Model(inputs, outputs, name="sign_cnn")
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# ------------------------------------------------------------------ 3. train
callbacks = [
    # Watch validation ACCURACY (not loss) so an untrained epoch-1 model can never be "restored"
    keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=10,
                                  restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
]
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=args.epochs,
                    batch_size=args.batch, class_weight=class_weight, callbacks=callbacks)

# ------------------------------------------------------------------ 4. evaluate
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
n_used = len(np.unique(pred))
print(f"\nTEST ACCURACY: {test_acc * 100:.2f}%   (model uses {n_used} of {len(labels)} signs)")

if test_acc < 0.5 or n_used < max(2, len(labels) // 2):
    raise SystemExit(
        "\n!! TRAINING FAILED: the model predicts only a few signs, so it was NOT saved.\n"
        "   1) Open models/data_preview.png - is the hand inside the box, in the right row?\n"
        "   2) Read the 'Quick sanity classifier' line above: if it is also low, the DATA is the problem.\n"
        "      Re-collect with a plain background, good light and 250+ varied images per sign.\n"
        "   3) If the sanity classifier was high, run again and send the epoch lines to your guide/me.")

report = pd.DataFrame(classification_report(y_test, pred, labels=range(len(labels)),
                                            target_names=labels, output_dict=True, zero_division=0)).T
report.to_csv(config.REPORT_CSV)
print(report.round(3).to_string())

cm = confusion_matrix(y_test, pred, labels=range(len(labels)))
fig, ax = plt.subplots(figsize=(7, 6))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
ax.set_yticks(range(len(labels)), labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix (test set)")
fig.tight_layout(); fig.savefig(config.CONFUSION_PNG, dpi=130); plt.close(fig)

hist = pd.DataFrame(history.history)
hist.index.name = "epoch"
hist.to_csv(config.HISTORY_CSV)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
hist[["accuracy", "val_accuracy"]].plot(ax=axes[0], title="Accuracy")
hist[["loss", "val_loss"]].plot(ax=axes[1], title="Loss")
fig.tight_layout(); fig.savefig(config.CURVES_PNG, dpi=130); plt.close(fig)

model.save(config.MODEL_PATH)
with open(config.LABELS_PATH, "w", encoding="utf-8") as f:
    json.dump(labels, f)
print(f"\nSaved model to {config.MODEL_PATH}\nNext: python realtime_desktop.py   or   streamlit run app.py")
