

import os, re, time, random
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import (ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
                                        CSVLogger, TensorBoard)
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# ==== MOUNT DRIVE ===========================================
# ============================================================
from google.colab import drive
drive.mount('/content/drive')


# ============================================================
# ==== DATA PATHS (Drive -> Local SSD) =======================
# ============================================================
drive_dataset_path = "/content/drive/MyDrive/Colab Notebooks/MMU_Dr_Hasanah_Project/Dataset_image"
local_dataset_path = "/content/Dataset_image"  # local SSD (fast)


# ============================================================
# ==== SMART COPY (only if missing) ==========================
# (Your requested block — kept exactly)
# ============================================================
if not os.path.exists(local_dataset_path) or not any(Path(local_dataset_path).rglob("*.png")):
    print("Copying dataset to local SSD... (first run or SSD was cleared)")
    # -a preserves tree; -h human sizes; --info shows progress
    !rsync -ah --info=progress2 "{drive_dataset_path}/" "{local_dataset_path}/"
    print("✅ Dataset copied to local SSD.")
else:
    print("✅ Dataset already exists on local SSD — skipping copy.")

# ==== OUTPUTS ====
ROOT = local_dataset_path                  # train/eval read from SSD
OUT_DIR = "/content/drive/MyDrive/Colab Notebooks/MMU_Dr_Hasanah_Project/DL_model_basic"
os.makedirs(OUT_DIR, exist_ok=True)

# ==== CONFIG ====
CLASSES = ["Good", "Moderate", "Poor"]
IMG_SIZE = (224, 224)
BATCH = 16
EPOCHS_FROZEN = 15
EPOCHS_FT = 10
MAX_SLICES_PER_PATIENT_PER_EPOCH = 12
SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)


# ============================================================
# ==== OPTIONAL: TUNING OVERRIDES FOR HIGHER ACCURACY ========
# (Uncomment these lines to train a bit longer & see more data)
# ============================================================
# IMG_SIZE = (224, 224)   # keep 224 for speed; you can try (256, 256) if VRAM allows
# BATCH = 12              # reduce batch if you raise IMG_SIZE
# EPOCHS_FROZEN = 20
# EPOCHS_FT = 15
# MAX_SLICES_PER_PATIENT_PER_EPOCH = 32  # see more slices each epoch


# ============================================================
# ==== HELPERS ===============================================
# ============================================================
def extract_pid(parts):
    for part in parts:
        m = re.match(r"UPM\d+", part.replace(" ", ""))
        if m: return m.group(0)
    return "UNK"

def load_img(path):
    img = tf.io.read_file(path)
    img = tf.io.decode_png(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.image.convert_image_dtype(img, tf.float32)
    return img


# ============================================================
# ==== BUILD MANIFEST ========================================
# ============================================================
rows = []
root = Path(ROOT)
for label in CLASSES:
    for p in (root / label).rglob("*.png"):
        pid = extract_pid(p.parts)
        rows.append({"filepath": str(p), "label": label, "patient_id": pid})
df = pd.DataFrame(rows)
assert not df.empty, "No PNG files found — check ROOT path and folder names (Good/Moderate/Poor)."
df.to_csv(os.path.join(OUT_DIR, "cbct_manifest.csv"), index=False)
print(f"Found {len(df)} images from {df['patient_id'].nunique()} patients.")


# ============================================================
# ==== PATIENT‑WISE TRAIN/VAL SPLIT ==========================
# ============================================================
patient_df = df.groupby("patient_id")["label"].first().reset_index()
gss = GroupShuffleSplit(n_splits=1, train_size=0.8, random_state=SEED)
train_idx, val_idx = next(gss.split(patient_df, groups=patient_df["patient_id"]))
train_pids = set(patient_df.iloc[train_idx]["patient_id"])
val_pids   = set(patient_df.iloc[val_idx]["patient_id"])

train_df = df[df["patient_id"].isin(train_pids)].reset_index(drop=True)
val_df   = df[df["patient_id"].isin(val_pids)].reset_index(drop=True)
print("Train patients:", train_df.patient_id.nunique(), "| Val patients:", val_df.patient_id.nunique())

# (sanity check — optional)
print("Train label counts:\n", train_df['label'].value_counts())
print("Val label counts:\n",   val_df['label'].value_counts())


# ============================================================
# ==== FILE LISTS & CLASS WEIGHTS ============================
# ============================================================
label_to_idx = {c:i for i,c in enumerate(CLASSES)}
train_files = [(r.filepath, label_to_idx[r.label]) for r in train_df.itertuples(index=False)]
val_files   = [(r.filepath, label_to_idx[r.label]) for r in val_df.itertuples(index=False)]

# Class weights (helps with imbalance)
y_train_labels = [lab for _, lab in train_files]
cw = compute_class_weight(class_weight='balanced',
                          classes=np.arange(len(CLASSES)),
                          y=y_train_labels)
class_weights = {i: float(cw[i]) for i in range(len(CLASSES))}
print("Class weights:", class_weights)


# ============================================================
# ==== INDEX BY PATIENT (balanced sampling per epoch) ========
# ============================================================
def build_patient_index(frame):
    p_index = defaultdict(list)
    for _, r in frame.iterrows():
        p_index[r["patient_id"]].append((r["filepath"], label_to_idx[r["label"]]))
    return p_index
train_pindex = build_patient_index(train_df)


# ============================================================
# ==== DATASETS (train aug; val no aug) ======================
# ============================================================
# Light augmentation knobs (safe defaults)
AUG_BRIGHT = 0.10
AUG_CONTRAST = (0.9, 1.1)
AUG_ZOOM = 0.10  # implemented via random crop & resize back

def random_zoom(img):
    h, w = IMG_SIZE
    dz = tf.random.uniform([], 1.0 - AUG_ZOOM, 1.0)  # 0.9~1.0
    nh, nw = tf.cast(dz*h, tf.int32), tf.cast(dz*w, tf.int32)
    img = tf.image.resize_with_crop_or_pad(img, nh, nw)
    img = tf.image.resize(img, IMG_SIZE)
    return img

def train_generator():
    rng = np.random.default_rng(SEED)
    patients = list(train_pindex.keys())
    while True:
        rng.shuffle(patients)
        for pid in patients:
            items = train_pindex[pid]
            rng.shuffle(items)
            for path, lab in items[:MAX_SLICES_PER_PATIENT_PER_EPOCH]:
                img = load_img(path)
                img = tf.image.random_flip_left_right(img, seed=SEED)
                img = tf.image.random_brightness(img, AUG_BRIGHT)
                img = tf.image.random_contrast(img, *AUG_CONTRAST)
                img = random_zoom(img)
                yield img.numpy(), tf.one_hot(lab, len(CLASSES)).numpy()

def files_to_dataset(file_label_list):
    def gen():
        for path, lab in file_label_list:
            img = load_img(path)
            yield img.numpy(), tf.one_hot(lab, len(CLASSES)).numpy()
    return tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            tf.TensorSpec(shape=(*IMG_SIZE,3), dtype=tf.float32),
            tf.TensorSpec(shape=(len(CLASSES),), dtype=tf.float32),
        )
    )

train_ds = tf.data.Dataset.from_generator(
    train_generator,
    output_signature=(
        tf.TensorSpec(shape=(*IMG_SIZE,3), dtype=tf.float32),
        tf.TensorSpec(shape=(len(CLASSES),), dtype=tf.float32),
    )
).batch(BATCH).prefetch(tf.data.AUTOTUNE)

val_ds = files_to_dataset(val_files).batch(BATCH).prefetch(tf.data.AUTOTUNE)


# ============================================================
# ==== MODEL (ResNet50 + regularized head) ===================
# ============================================================
inp = Input(shape=(*IMG_SIZE,3))
base = ResNet50(weights="imagenet", include_top=False, input_tensor=inp)

x = GlobalAveragePooling2D()(base.output)
x = Dense(512, activation="relu", kernel_regularizer=l2(1e-4))(x)  # slightly larger head + L2
x = Dropout(0.4)(x)
out = Dense(len(CLASSES), activation="softmax")(x)
model = Model(inp, out)

ckpt_path = os.path.join(OUT_DIR, "cbct_resnet50_basic.h5")
logdir = os.path.join(OUT_DIR, "tb_logs", time.strftime("%Y%m%d-%H%M%S"))
callbacks = [
    ModelCheckpoint(ckpt_path, monitor="val_accuracy", save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=3, verbose=1),
    CSVLogger(os.path.join(OUT_DIR, "training_log.csv")),
    TensorBoard(log_dir=logdir),
]

# Label smoothing (more robust)
loss_ls = CategoricalCrossentropy(label_smoothing=0.05)


# ============================================================
# ==== TRAIN (Phase 1: frozen backbone) ======================
# ============================================================
base.trainable = False
model.compile(optimizer=Adam(2e-4), loss=loss_ls, metrics=["accuracy"])

steps_per_epoch = int(sum(min(len(v), MAX_SLICES_PER_PATIENT_PER_EPOCH) for v in train_pindex.values()) / BATCH)
val_steps = int(np.ceil(len(val_files) / BATCH))
history = model.fit(
    train_ds,
    epochs=EPOCHS_FROZEN,
    steps_per_epoch=max(1, steps_per_epoch),
    validation_data=val_ds,
    validation_steps=val_steps,
    callbacks=callbacks,
    class_weight=class_weights
)


# ============================================================
# ==== TRAIN (Phase 2: fine‑tune deeper) =====================
# (unfreeze last ~100 layers; small LR)
# ============================================================
base.trainable = True
for layer in base.layers[:-100]:
    layer.trainable = False

model.compile(optimizer=Adam(1e-5), loss=loss_ls, metrics=["accuracy"])
history_ft = model.fit(
    train_ds,
    epochs=EPOCHS_FT,
    steps_per_epoch=max(1, steps_per_epoch),
    validation_data=val_ds,
    validation_steps=val_steps,
    callbacks=callbacks,
    class_weight=class_weights
)


# ============================================================
# ==== PLOTS: ACCURACY & LOSS ================================
# ============================================================
def plot_curves(history, history_ft, out_dir):
    h1 = {k: np.array(v) for k,v in history.history.items()}
    h2 = {k: np.array(v) for k,v in history_ft.history.items()}
    def m(key):
        a, b = h1.get(key, np.array([])), h2.get(key, np.array([]))
        return np.concatenate([a,b]) if a.size or b.size else np.array([])
    acc, val_acc = m("accuracy"), m("val_accuracy")
    loss, val_loss = m("loss"), m("val_loss")
    ft_start = len(h1.get("accuracy", []))

    plt.figure(figsize=(7,5)); plt.plot(acc,label="Train Acc"); plt.plot(val_acc,label="Val Acc")
    if ft_start>0: plt.axvline(ft_start-1, ls="--", alpha=0.6, label="Fine‑tune start")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Accuracy vs Epochs")
    plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(out_dir,"curve_accuracy.png"), dpi=300); plt.show()

    plt.figure(figsize=(7,5)); plt.plot(loss,label="Train Loss"); plt.plot(val_loss,label="Val Loss")
    if ft_start>0: plt.axvline(ft_start-1, ls="--", alpha=0.6, label="Fine‑tune start")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss vs Epochs")
    plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(out_dir,"curve_loss.png"), dpi=300); plt.show()

plot_curves(history, history_ft, OUT_DIR)


# ============================================================
# ==== EVALUATION HELPERS ====================================
# ============================================================
def files_to_dataset_onlyX(file_label_list, batch=BATCH):
    def gen():
        for path, _ in file_label_list:
            yield load_img(path).numpy()
    return tf.data.Dataset.from_generator(
        gen, output_signature=tf.TensorSpec(shape=(*IMG_SIZE,3), dtype=tf.float32)
    ).batch(batch)

def predict_on_files(model, file_label_list, batch=BATCH):
    dsX = files_to_dataset_onlyX(file_label_list, batch)
    y_true = np.array([lab for _, lab in file_label_list], dtype=int)
    y_pred = []
    for bx in dsX:
        p = model.predict(bx, verbose=0)
        y_pred += p.argmax(axis=1).tolist()
    return y_true, np.array(y_pred)

def save_cm_and_report(y_true, y_pred, labels, prefix):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=labels)
    disp.plot(cmap="Blues")
    plt.title(f"{prefix} Confusion Matrix")
    plt.savefig(os.path.join(OUT_DIR, f"{prefix.lower()}_confusion_matrix.png"), dpi=300)
    plt.show()
    # report (print + CSV)
    rep_txt = classification_report(y_true, y_pred, target_names=labels, digits=4)
    print(f"\n{prefix} Classification Report:\n{rep_txt}")
    rep_dict = classification_report(y_true, y_pred, target_names=labels, output_dict=True, digits=4)
    pd.DataFrame(rep_dict).to_csv(os.path.join(OUT_DIR, f"{prefix.lower()}_report.csv"))


# ============================================================
# ==== TRAIN & VAL CONFUSION MATRICES ========================
# ============================================================
y_true_train, y_pred_train = predict_on_files(model, train_files)
save_cm_and_report(y_true_train, y_pred_train, CLASSES, prefix="Train")

y_true_val, y_pred_val = predict_on_files(model, val_files)
save_cm_and_report(y_true_val, y_pred_val, CLASSES, prefix="Val")

print("\nModel saved to:", ckpt_path)
print("Outputs saved in:", OUT_DIR)
