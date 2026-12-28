import json
import platform
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

with open("config.json", "r", encoding="utf-8") as f:
    CFG = json.load(f)

SEED = CFG["seed"]
SIZE = tuple(CFG["image_size"])
BATCH = CFG["training"]["batch_size"]
EPOCHS = CFG["training"]["epochs"]
CLASSES = CFG["classes"]
N = len(CLASSES)
OUT = Path("outputs")


def load_images(part):
    x = np.stack(
        [np.asarray(tf.keras.utils.load_img(p, target_size=SIZE), dtype=np.float32) for p in part.path]
    ) / 255.0
    y = part.label.to_numpy()
    return x, y


def main():
    val = pd.read_csv(OUT / "val.csv")
    test = pd.read_csv(OUT / "test.csv")
    xv, yv = load_images(val)
    xt, yt = load_images(test)
    times = json.loads((OUT / "train_times.json").read_text(encoding="utf-8"))

    rows = []
    predictions = {}

    for name in CFG["models"]:
        model = tf.keras.models.load_model(OUT / f"{name}.keras")
        vp = model.predict(xv, verbose=0).argmax(axis=1)
        vf = precision_recall_fscore_support(yv, vp, labels=list(range(N)), average="macro", zero_division=0)[2]

        pred = model.predict(xt, verbose=0).argmax(axis=1)
        predictions[name] = pred
        pr, re, f, _ = precision_recall_fscore_support(
            yt, pred, labels=list(range(N)), average="macro", zero_division=0
        )

        rows.append(
            dict(
                model=name,
                val_macro_f1=vf,
                test_accuracy=accuracy_score(yt, pred),
                test_macro_precision=pr,
                test_macro_recall=re,
                test_macro_f1=f,
                params=model.count_params(),
                train_seconds=times[name],
            )
        )

        cm = confusion_matrix(yt, pred, labels=list(range(N)))
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(OUT / f"cm_{name}.csv")
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, xticks_rotation=90, colorbar=False)
        fig.tight_layout()
        fig.savefig(OUT / f"cm_{name}.png")
        plt.close(fig)

        # Kurva loss
        h = pd.read_csv(OUT / f"history_{name}.csv")
        fig, ax = plt.subplots()
        ax.plot(h["loss"], label="train")
        ax.plot(h["val_loss"], label="validation")
        ax.set(xlabel="Epoch (indeks 0)", ylabel="Loss", title=name)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / f"loss_{name}.png")
        plt.close(fig)

    results = pd.DataFrame(rows)
    results.to_csv(OUT / "results.csv", index=False)
    best = results.loc[results.val_macro_f1.idxmax(), "model"]
    print("Terpilih berdasarkan validasi:", best)

    errors = test.copy().reset_index(drop=True)
    errors["predicted"] = predictions[best]
    errors = errors[errors.label != errors.predicted].copy()
    errors["predicted_class"] = errors.predicted.map(dict(enumerate(CLASSES)))
    errors.to_csv(OUT / "errors_best.csv", index=False)
    print("Jumlah salah:", len(errors))

    env = dict(
        seed=SEED,
        python=platform.python_version(),
        tensorflow=tf.__version__,
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        epochs=EPOCHS,
        batch=BATCH,
        size=list(SIZE),
        classes=CLASSES,
        best=best,
    )
    (OUT / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
