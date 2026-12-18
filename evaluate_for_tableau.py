"""
Creates CSV files for the Tableau dashboard from the REAL validation results
of the waste classifier.

It rebuilds the same 80/20 split that train_model.py uses
(ImageDataGenerator with validation_split=0.2) and evaluates the model on the
20% validation images only.

Put this file in the repo root (next to waste_model.keras and the data/ folder):

    python evaluate_for_tableau.py

Output (folder tableau_data/):
    predictions.csv        one row per validation image
    class_metrics.csv      precision, recall, F1 and image count per class
    confusion_matrix.csv   true label, predicted label, count
"""
import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

MODEL_PATH = "waste_model.keras"
DATA_DIR = "data"
OUT_DIR = "tableau_data"
os.makedirs(OUT_DIR, exist_ok=True)

model = tf.keras.models.load_model(MODEL_PATH)
h, w = model.input_shape[1:3]

# Same settings as train_model.py, so this is the same validation split
datagen = ImageDataGenerator(validation_split=0.2, rescale=1.0 / 255)
val = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(h, w),
    batch_size=64,
    class_mode="categorical",
    subset="validation",
    shuffle=False,   # keeps predictions in the same order as the file names
)

labels = sorted(val.class_indices, key=val.class_indices.get)
print("Classes:", labels)

probs = model.predict(val, verbose=1)
true_idx = val.classes
pred_idx = np.argmax(probs, axis=1)

df = pd.DataFrame({
    "image": [os.path.basename(f) for f in val.filenames],
    "true_label": [labels[i] for i in true_idx],
    "predicted_label": [labels[i] for i in pred_idx],
    "confidence": probs[np.arange(len(pred_idx)), pred_idx],
    "correct": (true_idx == pred_idx).astype(int),
})
for i, name in enumerate(labels):
    df["prob_" + name] = probs[:, i]
df.to_csv(os.path.join(OUT_DIR, "predictions.csv"), index=False)

# confusion matrix in long format (easy to use as a Tableau heatmap)
cm = (df.groupby(["true_label", "predicted_label"]).size()
        .reindex(pd.MultiIndex.from_product([labels, labels],
                                            names=["true_label", "predicted_label"]),
                 fill_value=0)
        .reset_index(name="count"))
cm.to_csv(os.path.join(OUT_DIR, "confusion_matrix.csv"), index=False)

# precision / recall / F1 per class
rows = []
for c in labels:
    tp = int(((df.true_label == c) & (df.predicted_label == c)).sum())
    fp = int(((df.true_label != c) & (df.predicted_label == c)).sum())
    fn = int(((df.true_label == c) & (df.predicted_label != c)).sum())
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    rows.append({"class": c, "images": tp + fn, "precision": round(p, 4),
                 "recall": round(r, 4), "f1": round(f1, 4)})
metrics = pd.DataFrame(rows)
metrics.to_csv(os.path.join(OUT_DIR, "class_metrics.csv"), index=False)

print("\nValidation images per class:")
print(metrics[["class", "images"]].to_string(index=False))
print(f"\nValidation accuracy: {df.correct.mean():.2%} on {len(df)} images")
print("Saved CSV files in", OUT_DIR)