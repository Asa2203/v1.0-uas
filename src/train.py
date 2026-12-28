import json
import time
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import Sequential
from tensorflow.keras import layers as L

# Load konfigurasi
with open("config.json", "r", encoding="utf-8") as f:
    CFG = json.load(f)

SEED = CFG["seed"]
SIZE = tuple(CFG["image_size"])
BATCH = CFG["training"]["batch_size"]
EPOCHS = CFG["training"]["epochs"]
LR = CFG["training"]["learning_rate"]
CLASSES = CFG["classes"]
N = len(CLASSES)
OUT = Path("outputs")
OUT.mkdir(parents=True, exist_ok=True)


def prepare_data():
    root = Path(kagglehub.dataset_download(CFG["dataset_handle"]))
    rows = []
    rng = np.random.default_rng(SEED)

    for i, cl in enumerate(CLASSES):
        matches = [d for d in root.rglob(cl) if d.is_dir() and "color" in d.parts]
        if not matches:
            raise RuntimeError(f"Folder tidak ditemukan: {cl}; periksa struktur {root}")
        files = sorted(
            str(f) for f in matches[0].iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if len(files) < 10:
            raise RuntimeError(f"Data kurang: {cl}")
        rows.extend(
            (str(f), i, cl)
            for f in rng.choice(files, size=min(CFG["max_images_per_class"], len(files)), replace=False)
        )

    df = pd.DataFrame(rows, columns=["path", "label", "class"])
    trainval, test = train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)
    train, val = train_test_split(trainval, test_size=0.25, stratify=trainval.label, random_state=SEED)

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(OUT / f"{name}.csv", index=False)
        print(name, len(part), part["class"].value_counts().to_dict())

    return train, val, test


def load_images(part):
    x = np.stack(
        [np.asarray(tf.keras.utils.load_img(p, target_size=SIZE), dtype=np.float32) for p in part.path]
    ) / 255.0
    y = part.label.to_numpy()
    return x, y


def build_model(kind):
    if kind == "baseline":
        seq = [L.Flatten(), L.Dense(64, activation="relu")]
    elif kind == "proposed":
        seq = [
            L.Conv2D(16, 3, padding="same", activation="relu"),
            L.MaxPooling2D(),
            L.Conv2D(32, 3, padding="same", activation="relu"),
            L.MaxPooling2D(),
            L.Flatten(),
            L.Dense(64, activation="relu"),
        ]
    elif kind == "one_conv":
        seq = [
            L.Conv2D(16, 3, padding="same", activation="relu"),
            L.MaxPooling2D(),
            L.Flatten(),
            L.Dense(64, activation="relu"),
        ]
    elif kind == "dense_variant":
        seq = [
            L.Conv2D(16, 3, padding="same", activation="relu"),
            L.MaxPooling2D(),
            L.Flatten(),
            L.Dense(32, activation="relu"),
            L.Dense(64, activation="relu"),
        ]
    else:
        raise ValueError(kind)

    return Sequential([L.Input(shape=(*SIZE, 3)), *seq, L.Dense(N, activation="softmax")], name=kind)


def main():
    train, val, test = prepare_data()
    xtr, ytr = load_images(train)
    xv, yv = load_images(val)

    times = {}
    arch = []

    for name in CFG["models"]:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)

        model = build_model(name)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
            loss=CFG["training"]["loss"],
            metrics=["accuracy"],
        )

        for layer in model.layers:
            arch.append(
                dict(
                    model=name,
                    layer=layer.name,
                    type=type(layer).__name__,
                    output=str(layer.output.shape),
                    activation=getattr(getattr(layer, "activation", None), "__name__", "-"),
                    params=layer.count_params(),
                )
            )

        start = time.perf_counter()
        h = model.fit(xtr, ytr, validation_data=(xv, yv), epochs=EPOCHS, batch_size=BATCH, verbose=1)
        times[name] = time.perf_counter() - start

        pd.DataFrame(h.history).to_csv(OUT / f"history_{name}.csv", index=False)
        model.save(OUT / f"{name}.keras")

    pd.DataFrame(arch).to_csv(OUT / "architecture.csv", index=False)
    (OUT / "train_times.json").write_text(json.dumps(times, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
