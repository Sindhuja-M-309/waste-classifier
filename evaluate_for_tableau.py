"""
Creates CSV files for a Tableau dashboard from the REAL results of the
waste classifier. Put this file in the repo root (next to waste_model.keras,
labels.txt and the data/ folder) and run:

    python evaluate_for_tableau.py

Output (in the folder tableau_data/):
    predictions.csv         one row per image: true label, predicted label,
                            confidence, correct (1/0), probability per class
    class_metrics.csv       precision, recall, F1 and image count per class
    confusion_matrix.csv    true label, predicted label, count (long format)

Before you run it, check the three settings below.
"""
import os
import numpy as np
import pandas as pd
import tensorflow as tf

# ---- settings: check these against detect_waste.py / train_model.py ----
MODEL_PATH = "waste_model.keras"
LABELS_PATH = "labels.txt"
DATA_DIR = "data"
RESCALE = True   # True if detect_waste.py divides pixels by 255 before predicting
                 # (set False if the model already has a Rescaling layer inside)
# ------------------------------------------------------------------------

OUT_DIR = "tableau_data"
os.makedirs(OUT_DIR, exist_ok=True)

# labels.txt holds the five class names (comma or line separated)
with open(LABELS_PATH) as f:
    labels = [x.strip() for x in f.read().replace("\n", ",").split(",") if x.strip()]
print("Classes:", labels)

model = tf.keras.models.load_model(MODEL_PATH)
h, w = model.input_shape[1:3]
print(f"Model input size: {h}x{w}")

# Use a held-out test folder if there is one. Using training images would
# make the results look better than they are.
test_dir = os.path.join(DATA_DIR, "test")
if os.path.isdir(test_dir):
    root = test_dir
    print("Using held-out test images from", root)
else:
    root = DATA_DIR
    print("WARNING: no data/test folder found, so this uses ALL images in data/.")
    print("Some of them were used for training, so accuracy will look higher.")
    print("Label the dashboard accordingly, or point DATA_DIR to your test images.")

lower = {l.lower(): l for l in labels}
rows = []
for cls_folder in sorted(os.listdir(root)):
    cls_path = os.path.join(root, cls_folder)
    if not os.path.isdir(cls_path) or cls_folder.lower() not in lower:
        continue
    true_label = lower[cls_folder.lower()]
    for fname in sorted(os.listdir(cls_path)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
            continue
        rows.append((os.path.join(cls_path, fname), true_label))

print("Images found:", len(rows))
if not rows:
    raise SystemExit("No images found. Check DATA_DIR and the class folder names.")


def load(path):
    img = tf.keras.utils.load_img(path, target_size=(h, w))
    arr = tf.keras.utils.img_to_array(img)
    return arr / 255.0 if RESCALE else arr


records = []
batch, meta = [], []


def flush():
    global batch, meta
    if not batch:
        return
    probs = model.predict(np.stack(batch), verbose=0)
    for (path, true_label), p in zip(meta, probs):
        pred_idx = int(np.argmax(p))
        rec = {
            "image": os.path.basename(path),
            "true_label": true_label,
            "predicted_label": labels[pred_idx],
            "confidence": float(p[pred_idx]),
            "correct": int(labels[pred_idx] == true_label),
        }
        for i, name in enumerate(labels):
            rec["prob_" + name] = float(p[i])
        records.append(rec)
    batch, meta = [], []


for path, true_label in rows:
    batch.append(load(path))
    meta.append((path, true_label))
    if len(batch) == 64:
        flush()
flush()

df = pd.DataFrame(records)
df.to_csv(os.path.join(OUT_DIR, "predictions.csv"), index=False)

# confusion matrix (long format, easy to use as a Tableau heatmap)
cm = (df.groupby(["true_label", "predicted_label"]).size()
        .reindex(pd.MultiIndex.from_product([labels, labels],
                                            names=["true_label", "predicted_label"]),
                 fill_value=0)
        .reset_index(name="count"))
cm.to_csv(os.path.join(OUT_DIR, "confusion_matrix.csv"), index=False)

# precision / recall / F1 per class
metrics = []
for c in labels:
    tp = int(((df.true_label == c) & (df.predicted_label == c)).sum())
    fp = int(((df.true_label != c) & (df.predicted_label == c)).sum())
    fn = int(((df.true_label == c) & (df.predicted_label != c)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    metrics.append({"class": c, "images": tp + fn, "precision": round(precision, 4),
                    "recall": round(recall, 4), "f1": round(f1, 4)})
pd.DataFrame(metrics).to_csv(os.path.join(OUT_DIR, "class_metrics.csv"), index=False)

print(f"\nOverall accuracy: {df.correct.mean():.2%} on {len(df)} images")
print("Saved CSV files in", OUT_DIR)
