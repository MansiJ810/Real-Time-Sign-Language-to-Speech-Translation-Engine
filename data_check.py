"""
Checks your collected images BEFORE training (no TensorFlow needed).
Run:  python data_check.py
Creates models/data_preview.png (a grid: one row per sign) - open it and look at it!
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

import config
import utils


def load_dataset():
    rows = [{"path": str(p), "label": p.parent.name} for p in sorted(config.IMAGES_DIR.glob("*/*.png"))]
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No images found. Run  python collect_data.py  first.")
    X = np.stack([utils.imread_gray(p) for p in df["path"]])
    return df, X


def check_dataset(df=None, X=None):
    """Prints a health report. Returns the quick kNN accuracy (0-1)."""
    if df is None:
        df, X = load_dataset()
    label_arr = df["label"].astype(str).to_numpy(dtype=object)   # plain NumPy (pandas 3 uses Arrow text)
    labels = sorted(set(label_arr))
    config.MODEL_DIR.mkdir(exist_ok=True)

    # ---- 1. per-class statistics
    stats = []
    for l in labels:
        imgs = X[label_arr == l].astype("float32")
        stats.append({"sign": l, "images": len(imgs),
                      "brightness": round(float(imgs.mean()), 1),
                      "variety": round(float(imgs.std(axis=0).mean()), 1)})
    stats = pd.DataFrame(stats)
    print("\n=== DATA REPORT ===")
    print(stats.to_string(index=False))
    print("(variety near 0 means the images of that sign are all the same)\n")

    # ---- 2. preview grid
    cols = 8
    fig, axes = plt.subplots(len(labels), cols, figsize=(cols * 1.1, len(labels) * 1.1))
    axes = np.atleast_2d(axes)
    rng = np.random.default_rng(0)
    for r, l in enumerate(labels):
        idx = np.where(label_arr == l)[0]
        pick = rng.choice(idx, size=min(cols, len(idx)), replace=False)
        for c in range(cols):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(pick):
                ax.imshow(X[pick[c]], cmap="gray", vmin=0, vmax=255)
            if c == 0:
                ax.set_title(l, fontsize=7, loc="left")
    fig.tight_layout()
    fig.savefig(config.MODEL_DIR / "data_preview.png", dpi=110)
    plt.close(fig)
    print(f"Saved {config.MODEL_DIR / 'data_preview.png'}  <- open it: does each row show the right sign?")

    # ---- 3. can a very simple classifier already tell the signs apart?
    small = np.stack([utils.cv2.resize(x, (32, 32), interpolation=utils.cv2.INTER_AREA) for x in X])
    small = small.reshape(len(small), -1).astype("float32") / 255.0
    Xtr, Xte, ytr, yte = train_test_split(small, label_arr, test_size=0.3,
                                          stratify=label_arr, random_state=0)
    acc = KNeighborsClassifier(n_neighbors=3).fit(Xtr, ytr).score(Xte, yte)
    print(f"\nQuick sanity classifier (kNN) accuracy: {acc * 100:.1f}%   (random guessing = {100 / len(labels):.0f}%)")

    problems = []
    if stats["images"].min() < 100:
        problems.append(f"'{stats.loc[stats['images'].idxmin(), 'sign']}' has only {stats['images'].min()} images - collect 250+.")
    if stats["images"].max() > 3 * stats["images"].min():
        problems.append("Sign counts are very uneven - collect more for the small ones.")
    if (stats["variety"] < 3).any():
        problems.append("Some signs have almost identical images - move your hand slightly while capturing.")
    if acc < 0.5:
        problems.append("The signs are NOT distinguishable in your data. Open data_preview.png: is the hand inside the "
                        "green box? Is the right sign in the right row? Re-collect with a plain background and good light.")
    if problems:
        print("\n!! PROBLEMS FOUND:")
        for p in problems:
            print("   -", p)
    else:
        print("\nData looks healthy - go ahead and train.")
    return acc


if __name__ == "__main__":
    check_dataset()
