"""A small, honest hyperparameter sweep (grid search) for the VGG16 transfer-learning recipe.

    python tune.py --data_root /content/data/banana_small --out_root /content/drive/MyDrive/banana_results
    python tune.py --data_root ... --dry_run        # just list the trials

WHAT IS SWEPT (defaults; every list can be changed on the command line):
  aug_level   1 (original augmentation) vs 2 (stronger: more zoom, color, blur, noise)
  lr2         learning rate while fine-tuning the encoder: 1e-5, 3e-5, 1e-4
  unfreeze    block5 only vs block4+block5
  dropout     0.5 only (add values with --dropouts 0.3 0.5 to widen the grid)
=> 2 x 3 x 2 x 1 = 12 trials.  Everything else stays at the train.py defaults.

HOW A TRIAL IS SCORED: each trial runs train.py (with --skip_test, so the TEST SET IS NEVER TOUCHED)
on a reduced budget, then the trained model is scored on the VALIDATION images twice:
  clean      the validation images as they are
  corrupted  the same images, each with ONE fixed corruption (blur, low light, color cast,
             noise or heavy JPEG compression; same corruption for the same image in every trial)
objective = mean of the two macro-F1 scores. Clean accuracy alone is near its ceiling (~99%), so it
can't tell settings apart, and the corrupted score rewards robustness, which is the project's goal.

Resumable: a finished trial is skipped when you re-run the same command (train.py itself also resumes
a trial that was cut off). Results: <out_root>/<sweep_name>/sweep_results.csv and summary.txt.
Nothing from the other datasets is used here, so they remain clean tests of the final choice.
"""
import argparse
import itertools
import json
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score
from tensorflow import keras

import data

CORRUPTIONS = ["blur", "low_light", "color_cast", "noise", "jpeg"]


# ----------------------------------------------------------------------------
# fixed validation corruptions
# ----------------------------------------------------------------------------
def _corrupt(img, kind, idx):
    """img: float32 [0, 255]. Same corruption for the same image every time (noise is seeded by idx)."""
    def blur():
        x = tf.range(-4, 5, dtype=tf.float32)
        k1 = tf.exp(-tf.square(x) / (2.0 * 2.0 ** 2))
        k1 = k1 / tf.reduce_sum(k1)
        kernel = tf.tile((k1[:, None] * k1[None, :])[:, :, None, None], [1, 1, 3, 1])
        return tf.ensure_shape(tf.nn.depthwise_conv2d(img[None], kernel, [1, 1, 1, 1], "SAME")[0], img.shape)

    def low_light():
        return (img - 128.0) * 0.7 + 128.0 - 40.0

    def color_cast():
        return img * tf.constant([1.15, 1.0, 0.80])

    def noise():
        return img + tf.random.stateless_normal(tf.shape(img), seed=tf.stack([tf.constant(7), idx]), stddev=15.0)

    def jpeg():
        u8 = tf.cast(tf.clip_by_value(img, 0.0, 255.0), tf.uint8)
        return tf.cast(tf.image.adjust_jpeg_quality(u8, 15), tf.float32)

    out = tf.switch_case(kind, [blur, low_light, color_cast, noise, jpeg])
    return tf.clip_by_value(out, 0.0, 255.0)


def corrupted_dataset(df, class_names, img_size, batch_size, backbone):
    df = df[df["label"].isin(class_names)].reset_index(drop=True)
    idx_of = {c: i for i, c in enumerate(class_names)}
    labels = df["label"].map(idx_of).values.astype("int32")
    kinds = (np.arange(len(df)) % len(CORRUPTIONS)).astype("int32")
    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, labels, kinds, np.arange(len(df)).astype("int32")))
    pre = __import__("backbones").get(backbone).preprocess

    def load(path, label, kind, i):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.image.resize(img, [img_size, img_size], antialias=True)
        img = tf.cast(tf.saturate_cast(img, tf.uint8), tf.float32)  # same rounding as the clean pipeline
        img = tf.ensure_shape(img, [img_size, img_size, 3])
        return pre(_corrupt(img, kind, i)), label

    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def score_trial(run_dir, val_df, class_names, batch_size=64):
    saved = json.loads((run_dir / "history.json").read_text())
    a = saved["args"]
    img_size, backbone = a["img_size"], a.get("backbone", "vgg16")
    model = keras.models.load_model(run_dir / "model.keras")
    y = val_df[val_df["label"].isin(class_names)]["label"].map({c: i for i, c in enumerate(class_names)}).values
    clean = data.make_dataset(val_df, class_names, img_size=img_size, batch_size=batch_size,
                              training=False, backbone=backbone)
    f1_clean = f1_score(y, model.predict(clean, verbose=0).argmax(1), average="macro")
    corr = corrupted_dataset(val_df, class_names, img_size, batch_size, backbone)
    pred_c = model.predict(corr, verbose=0).argmax(1)
    f1_corr = f1_score(y, pred_c, average="macro")
    per_kind = {k: float(f1_score(y[np.arange(len(y)) % len(CORRUPTIONS) == i],
                                  pred_c[np.arange(len(y)) % len(CORRUPTIONS) == i], average="macro"))
                for i, k in enumerate(CORRUPTIONS)}
    ph2 = saved.get("phase2", {})
    return {"f1_clean": float(f1_clean), "f1_corrupted": float(f1_corr),
            "objective": float((f1_clean + f1_corr) / 2),
            "best_val_loss_phase2": float(min(ph2["val_loss"])) if ph2.get("val_loss") else float("nan"),
            "epochs_phase1": len(saved.get("phase1", {}).get("loss", [])),
            "epochs_phase2": len(ph2.get("loss", [])), **{f"f1_{k}": v for k, v in per_kind.items()}}


# ----------------------------------------------------------------------------
def trial_name(aug, lr2, unfreeze, dropout):
    ub = "-".join(unfreeze.replace("block", "b").split("+"))
    return f"aug{aug}_lr{lr2:g}_ft{ub}_do{dropout:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_root", default="results/tune")
    ap.add_argument("--sweep_name", default="sweep1")
    ap.add_argument("--splits_csv", default="splits/splits_blocks100.csv")
    ap.add_argument("--split_mode", default="blocks", choices=["random", "blocks", "folder"])
    ap.add_argument("--block_size", type=int, default=100)
    ap.add_argument("--aug_levels", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--lr2s", type=float, nargs="+", default=[1e-5, 3e-5, 1e-4])
    ap.add_argument("--unfreezes", nargs="+", default=["block5", "block4+block5"],
                    help="use + between blocks, e.g. block4+block5")
    ap.add_argument("--dropouts", type=float, nargs="+", default=[0.5])
    ap.add_argument("--max_per_class", type=int, default=1500, help="training images per class per trial")
    ap.add_argument("--epochs1", type=int, default=4)
    ap.add_argument("--epochs2", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_trials", type=int, default=None, help="run only the first N trials of a seeded shuffle")
    ap.add_argument("--train_args", default="", help='extra flags for train.py, e.g. "--weights none --img_size 64"')
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    trials = list(itertools.product(args.aug_levels, args.lr2s, args.unfreezes, args.dropouts))
    random.Random(0).shuffle(trials)  # a partial run is then a balanced random subset of the grid
    if args.max_trials:
        trials = trials[:args.max_trials]
    sweep_dir = Path(args.out_root) / args.sweep_name
    print(f"{len(trials)} trials, budget per trial: <= {args.max_per_class} train images/class, "
          f"{args.epochs1}+{args.epochs2} epochs (early stopping on)")
    for t in trials:
        print("  ", trial_name(*t))
    if args.dry_run:
        return
    if not Path(args.splits_csv).exists():
        raise SystemExit(f"{args.splits_csv} not found. Tuning must use the committed split, so it won't create one.")

    df = data.scan_dataset(args.data_root)
    _, val_df, _ = data.make_splits(df, args.data_root, split_csv=args.splits_csv)  # the TEST part is never used
    class_names = sorted(df["label"].unique())
    sweep_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    done_now = 0
    for n, (aug, lr2, unfreeze, dropout) in enumerate(trials, 1):
        name = trial_name(aug, lr2, unfreeze, dropout)
        run_dir = sweep_dir / name
        result_file = run_dir / "trial_result.json"
        if result_file.exists():
            print(f"[{n}/{len(trials)}] {name}: already done, skipping")
            continue
        t0 = time.time()
        cmd = [sys.executable, "train.py", "--data_root", args.data_root, "--run_name", name,
               "--out_root", str(sweep_dir), "--split_mode", args.split_mode, "--block_size", str(args.block_size),
               "--splits_csv", args.splits_csv, "--max_per_class", str(args.max_per_class),
               "--epochs1", str(args.epochs1), "--epochs2", str(args.epochs2), "--lr2", str(lr2),
               "--unfreeze", unfreeze.replace("+", ","), "--dropout", str(dropout), "--aug_level", str(aug),
               "--seed", str(args.seed), "--skip_test"] + shlex.split(args.train_args)
        print(f"[{n}/{len(trials)}] {name}: training ...", flush=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "train.log", "a") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not (run_dir / "history.json").exists():
            tail = (run_dir / "train.log").read_text().splitlines()[-8:]
            print(f"   FAILED (exit {rc}); last log lines:\n   " + "\n   ".join(tail))
            continue
        res = score_trial(run_dir, val_df, class_names)
        res.update({"trial": name, "aug_level": aug, "lr2": lr2, "unfreeze": unfreeze, "dropout": dropout,
                    "minutes": round((time.time() - t0) / 60, 1)})
        result_file.write_text(json.dumps(res, indent=2))
        done_now += 1
        elapsed = (time.time() - t_start) / 60
        left = len(trials) - n
        print(f"   clean F1 {res['f1_clean']:.3f} | corrupted F1 {res['f1_corrupted']:.3f} | objective "
              f"{res['objective']:.3f} | {res['minutes']} min | est. {elapsed / done_now * left:.0f} min left", flush=True)

    # ---- summary ----
    rows = [json.loads(p.read_text()) for p in sorted(sweep_dir.glob("*/trial_result.json"))]
    if not rows:
        raise SystemExit("No finished trials.")
    res = pd.DataFrame(rows).sort_values("objective", ascending=False).reset_index(drop=True)
    res.to_csv(sweep_dir / "sweep_results.csv", index=False)
    lines = [f"Sweep '{args.sweep_name}': {len(res)} finished trials (validation scores; test set never used)", ""]
    cols = ["trial", "f1_clean", "f1_corrupted", "objective", "best_val_loss_phase2", "epochs_phase2", "minutes"]
    lines.append(res[cols].round(4).to_string(index=False))
    lines.append("\nAverage objective by setting (each averages over the other settings; main effects only):")
    for factor in ("aug_level", "lr2", "unfreeze", "dropout"):
        if res[factor].nunique() > 1:
            lines.append(res.groupby(factor)["objective"].agg(["mean", "count"]).round(4).to_string())
    best = res.iloc[0]
    spread = res["objective"].max() - res["objective"].min()
    lines += ["", f"Best trial: {best['trial']} (objective {best['objective']:.4f}; the whole sweep spans {spread:.4f}).",
              "CAUTION: one seed per trial. Differences smaller than about 0.005 are probably noise: re-run the top 2-3",
              "settings with 2 more seeds (change --seed and --sweep_name) before declaring a winner.",
              "", "Retrain the best setting with the FULL budget (full data, default epochs) under a new name:",
              f"  python train.py --data_root {args.data_root} --run_name tuned_{best['trial']} --split_mode {args.split_mode} "
              f"--block_size {args.block_size} --splits_csv {args.splits_csv} --lr2 {best['lr2']:g} "
              f"--unfreeze {str(best['unfreeze']).replace('+', ',')} --dropout {best['dropout']:g} --aug_level {int(best['aug_level'])} "
              f"--out_root {args.out_root}"]
    text = "\n".join(lines)
    print("\n" + text)
    (sweep_dir / "summary.txt").write_text(text)


if __name__ == "__main__":
    main()
