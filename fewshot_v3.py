"""Few-shot learning: how many labeled photos does it take to learn a banana disease?

    python fewshot.py --manifest manifests/bananalsd.csv --data_root /content/data/bananalsd \
        --imagenet --run tanzania=/content/drive/MyDrive/banana_results/vgg16_blocks100 \
        --out_dir /content/drive/MyDrive/banana_results/fewshot

PROTOCOL (N-way, k-shot, all classes from ONE dataset, so the photo style can't give the answer away)
  1. Embed every image once with each "embedder": frozen ImageNet VGG16 (--imagenet), frozen ImageNet
     MobileNetV3 (--imagenet_mobilenet small large), and/or the encoder of a model you trained on the Tanzania
     data (--run NAME=RUN_DIR, VGG16 or MobileNetV3: the right preprocessing is read from the run). Embeddings are cached
     in <out_dir>/embeddings/, so the TF-free part below can be re-run anywhere in seconds.
  2. Split the images by GROUP (photo session / index block from the manifest) into a support pool and
     a test set, so test images never share a group with the images the model learned from.
     This is repeated for --splits different random group splits.
  3. For each k and each split, draw --episodes random sets of k labeled images per class from the
     pool (the "support set"), build a classifier from only those, and score it on the whole test set.
  4. Two classifiers on the (L2-normalized) embeddings:
       prototype  each class = the mean embedding of its k images; predict the nearest class (cosine)
       logreg     a logistic-regression head trained on the k*N support images ("train a new head")
Reported: accuracy, macro-F1, per-class recall (mean +- sd over all episodes). For the prototype
classifier also: can its confidence tell right from wrong? (AUROC of confidence vs correctness) and
accuracy on its 80% most confident predictions.

CAUTIONS: (a) group structure for BananaLSD is a precaution, not verified; (b) classes are imbalanced, so
look at macro-F1 and per-class recall, not accuracy alone; (c) the logistic-regression settings are
untuned defaults; (d) this measures learning a class IN the new domain, not detecting that a disease
is new; that combination ("flag, then learn") comes next.
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


# ----------------------------------------------------------------------------
# embeddings (the only part that needs TensorFlow; results are cached)
# ----------------------------------------------------------------------------
def compute_embeddings(df, source, args):
    import tensorflow as tf  # noqa: F401  (imported lazily so cached runs need no TensorFlow)
    from tensorflow import keras
    import data

    if source == "imagenet":
        weights = None if args.imagenet_weights == "none" else "imagenet"
        emb_model = keras.applications.VGG16(include_top=False, weights=weights, pooling="avg",
                                             input_shape=(args.img_size, args.img_size, 3))
        backbone, img_size = "vgg16", args.img_size
    elif source.startswith("imagenet:"):  # e.g. imagenet:mobilenetv3_small (frozen ImageNet weights, never trained here)
        import backbones
        backbone = source.split(":", 1)[1]
        weights = None if args.imagenet_weights == "none" else "imagenet"
        base = backbones.get(backbone).build(args.img_size, weights)
        emb_model = keras.Model(base.input, keras.layers.GlobalAveragePooling2D()(base.output))
        img_size = args.img_size
    else:
        run_dir = Path(source)
        saved = {}
        if (run_dir / "history.json").exists():
            saved = json.loads((run_dir / "history.json").read_text()).get("args", {})
        backbone, img_size = saved.get("backbone", "vgg16"), saved.get("img_size", args.img_size)
        model = keras.models.load_model(run_dir / "model.keras")
        if args.layer == "gap":  # the encoder's pooled features, before the Tanzania-specific head
            layer = next(l for l in model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
            out = layer.output
        else:
            out = model.get_layer("features").output
        emb_model = keras.Model(model.inputs, out)
    ds = data.make_dataset(df.assign(label="x"), ["x"], img_size=img_size, batch_size=64,
                           training=False, backbone=backbone)
    return emb_model.predict(ds, verbose=0).astype("float32")


def get_embeddings(df, name, source, cache_dir, args):
    cache = cache_dir / f"{args.manifest_stem}_{name}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["rel_path"]) == list(df["rel_path"]):
            print(f"[{name}] embeddings loaded from cache")
            return z["emb"]
    missing = [p for p in df["path"] if not Path(p).exists()]
    if missing:  # only checked when embeddings must be computed; cached runs don't need the images
        raise SystemExit(
            f"\n{len(missing)} of {len(df)} images listed in the manifest were not found "
            f"(e.g. {missing[0]}).\nIs --data_root right, and did the unzip finish in THIS session? "
            f"Check with:  ls \"{Path(missing[0]).parents[1]}\"")
    print(f"[{name}] computing embeddings for {len(df)} images ...", flush=True)
    emb = compute_embeddings(df, source, args)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, rel_path=df["rel_path"].values, emb=emb)
    return emb


# ----------------------------------------------------------------------------
# splits and episodes
# ----------------------------------------------------------------------------
def group_split(y, groups, seed, min_pool, min_test, class_names, tries=300):
    """Split rows into (pool, test) so that no group is on both sides and every class has enough of each."""
    n_classes = len(set(y))
    for t in range(tries):
        sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed * 1000 + t)
        try:
            a, b = next(sgkf.split(np.zeros(len(y)), y, groups))
        except ValueError:  # e.g. fewer than 2 groups in total
            continue
        pool, test = (a, b) if t % 2 == 0 else (b, a)
        cp, ct = np.bincount(y[pool], minlength=n_classes), np.bincount(y[test], minlength=n_classes)
        if (cp >= min_pool).all() and (ct >= min_test).all():
            return pool, test
    raise SystemExit(
        f"Could not find a group split with >= {min_pool} pool and >= {min_test} test images for every class "
        f"after {tries} tries. Groups per class: " +
        ", ".join(f"{class_names[c]}: {len(set(groups[y == c]))}" for c in range(n_classes)) +
        ". Use a smaller --ks, drop the smallest class with --classes, or build coarser/finer groups.")


def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def episode_metrics(pred, y_test, n_classes, conf=None):
    out = {"acc": float((pred == y_test).mean()),
           "macro_f1": float(f1_score(y_test, pred, labels=range(n_classes), average="macro", zero_division=0))}
    for c in range(n_classes):
        m = y_test == c
        out[f"recall_{c}"] = float((pred[m] == c).mean())
    if conf is not None:
        correct = pred == y_test
        out["acc_at_80cov"] = float(correct[np.argsort(-conf)[: int(np.ceil(0.8 * len(conf)))]].mean())
        out["auroc_conf"] = float(roc_auc_score(correct, conf)) if 0 < correct.sum() < len(correct) else np.nan
    return out


def run_episodes(emb, y, groups, class_names, name, args):
    rows = []
    n_classes = len(class_names)
    emb = l2(emb)
    for r in range(args.splits):
        pool, test = group_split(y, groups, r, max(args.ks), args.min_test, class_names)
        pool_by_class = [pool[y[pool] == c] for c in range(n_classes)]
        for k in args.ks:
            for e in range(args.episodes):
                rng = np.random.default_rng(100000 * r + 100 * k + e)  # same draws for every embedder
                sup = np.concatenate([rng.choice(p, k, replace=False) for p in pool_by_class])
                sup_y = y[sup]
                # prototype classifier
                protos = l2(np.stack([emb[sup][sup_y == c].mean(axis=0) for c in range(n_classes)]))
                probs = softmax(args.temperature * (emb[test] @ protos.T))
                m = episode_metrics(probs.argmax(1), y[test], n_classes, conf=probs.max(1))
                rows.append({"embedder": name, "clf": "prototype", "k": k, "split": r, "episode": e, **m})
                # logistic-regression head
                clf = LogisticRegression(C=10.0, max_iter=500).fit(emb[sup], sup_y)
                m = episode_metrics(clf.predict(emb[test]), y[test], n_classes)
                rows.append({"embedder": name, "clf": "logreg", "k": k, "split": r, "episode": e, **m})
    return rows


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--imagenet", action="store_true", help="include frozen ImageNet VGG16 as an embedder (named 'imagenet')")
    ap.add_argument("--imagenet_mobilenet", nargs="+", choices=["small", "large"], default=[],
                    help="include frozen ImageNet MobileNetV3 (small and/or large) as embedders; "
                         "the like-for-like comparison for a trained MobileNetV3 run")
    ap.add_argument("--run", action="append", default=[], metavar="NAME=RUN_DIR",
                    help="include the encoder of a trained run as an embedder (repeatable)")
    ap.add_argument("--layer", default="gap", choices=["gap", "features"], help="which layer of a --run model to embed")
    ap.add_argument("--classes", nargs="+", default=None, help="labels to use (default: leaf classes with enough images)")
    ap.add_argument("--organ", default="leaf")
    ap.add_argument("--min_images", type=int, default=40, help="drop classes with fewer kept images than this")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    ap.add_argument("--episodes", type=int, default=50, help="random support sets per k per split")
    ap.add_argument("--splits", type=int, default=5, help="different random group splits")
    ap.add_argument("--min_test", type=int, default=10, help="minimum test images per class in each split")
    ap.add_argument("--temperature", type=float, default=20.0, help="softmax scale for prototype confidence")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--imagenet_weights", default="imagenet", help="'none' only for offline tests")
    ap.add_argument("--out_dir", default="results/fewshot")
    ap.add_argument("--regroup", type=int, default=None, metavar="N",
                    help="ignore the manifest groups; use blocks of N file indexes within each class "
                         "(only for index-named files like BananaLSD). Larger N = stricter, a leakage sensitivity check.")
    ap.add_argument("--embeddings_dir", default=None,
                    help="where cached embeddings live (default: <out_dir>/<manifest>/embeddings). Point several "
                         "runs at one folder to reuse embeddings without recomputing.")
    args = ap.parse_args()
    args.manifest_stem = Path(args.manifest).stem
    if not args.imagenet and not args.imagenet_mobilenet and not args.run:
        raise SystemExit("Choose at least one embedder: --imagenet, --imagenet_mobilenet small/large, and/or --run NAME=RUN_DIR")
    embedders = (({"imagenet": "imagenet"} if args.imagenet else {})
                 | {f"imagenet_mnv3{v}": f"imagenet:mobilenetv3_{v}" for v in args.imagenet_mobilenet}
                 | dict(r.split("=", 1) for r in args.run))

    m = pd.read_csv(args.manifest)
    m = m[m["keep"]]
    if args.organ != "all":
        m = m[m["organ"] == args.organ]
    counts = m["label"].value_counts()
    class_names = args.classes or sorted(counts[counts >= args.min_images].index)
    if len(class_names) < 2:
        raise SystemExit(f"Need at least 2 classes, found {class_names}. Check --organ, --min_images and --classes.")
    m = m[m["label"].isin(class_names)].reset_index(drop=True)
    print("Classes (kept images):", {c: int((m['label'] == c).sum()) for c in class_names})
    root = Path(args.data_root)
    m["path"] = [str(root / r) for r in m["rel_path"]]
    if args.regroup:
        nums = m["rel_path"].map(lambda p: int(re.findall(r"\d+", Path(p).stem)[-1]))
        m["group"] = m["label"] + "|i" + (nums // args.regroup).astype(str)
    y = m["label"].map({c: i for i, c in enumerate(class_names)}).values
    groups = m["group"].values
    print(f"Groups per class: " + ", ".join(f"{c}: {m.loc[m['label'] == c, 'group'].nunique()}" for c in class_names))

    out_dir = Path(args.out_dir) / args.manifest_stem
    rows = []
    for name, source in embedders.items():
        cache_dir = Path(args.embeddings_dir) if args.embeddings_dir else out_dir / "embeddings"
        emb = get_embeddings(m, name, source, cache_dir, args)
        rows += run_episodes(emb, y, groups, class_names, name, args)
    ep = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep.to_csv(out_dir / "episodes.csv", index=False)

    # ---------- summaries ----------
    metric_cols = ["acc", "macro_f1"] + [f"recall_{c}" for c in range(len(class_names))] + ["acc_at_80cov", "auroc_conf"]
    summ = ep.groupby(["embedder", "clf", "k"])[metric_cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(out_dir / "summary.csv", index=False)

    grouping = f"index blocks of {args.regroup}" if args.regroup else "manifest groups"
    lines = [f"Few-shot on {args.manifest} | grouping: {grouping} | classes {class_names} | {args.splits} group splits x "
             f"{args.episodes} episodes per k | majority-class share of the data: {np.bincount(y).max() / len(y):.2f}"]

    def table(metric, title, clfs=None):
        lines.append(f"\n{title}  (mean +- sd over episodes; columns = k labeled images per class)")
        lines.append(f"{'embedder / classifier':<28}" + "".join(f"{'k=' + str(k):>14}" for k in args.ks))
        for (emb_name, clf), g in summ.groupby(["embedder", "clf"]):
            if clfs and clf not in clfs:
                continue
            cells = []
            for k in args.ks:
                row = g[g["k"] == k].iloc[0]
                cells.append(f"{row[metric + '_mean']:.3f}+-{row[metric + '_std']:.3f}")
            lines.append(f"{emb_name + ' / ' + clf:<28}" + "".join(f"{c:>14}" for c in cells))

    table("macro_f1", "MACRO-F1")
    table("acc", "ACCURACY")
    table("acc_at_80cov", "ACCURACY ON THE 80% MOST CONFIDENT PREDICTIONS (prototype)", clfs=["prototype"])
    table("auroc_conf", "AUROC OF CONFIDENCE FOR 'PREDICTION IS CORRECT' (prototype; 0.5 = confidence is useless)",
          clfs=["prototype"])
    k_show = args.ks[len(args.ks) // 2]
    lines.append(f"\nPER-CLASS RECALL at k={k_show}")
    lines.append(f"{'embedder / classifier':<28}" + "".join(f"{c[:16]:>18}" for c in class_names))
    for (emb_name, clf), g in summ.groupby(["embedder", "clf"]):
        row = g[g["k"] == k_show].iloc[0]
        lines.append(f"{emb_name + ' / ' + clf:<28}" + "".join(f"{row[f'recall_{i}_mean']:>18.3f}" for i in range(len(class_names))))
    text = "\n".join(lines)
    print("\n" + text)
    (out_dir / "summary.txt").write_text(text)

    # ---------- plot ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in zip(axes, ["macro_f1", "acc"], ["Macro-F1", "Accuracy"]):
        for (emb_name, clf), g in summ.groupby(["embedder", "clf"]):
            g = g.sort_values("k")
            ax.plot(g["k"], g[f"{metric}_mean"], marker="o", label=f"{emb_name} / {clf}",
                    ls="-" if clf == "prototype" else "--")
            ax.fill_between(g["k"], g[f"{metric}_mean"] - g[f"{metric}_std"], g[f"{metric}_mean"] + g[f"{metric}_std"], alpha=0.12)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(args.ks)
        ax.set_xticklabels(args.ks)
        ax.set_xlabel("labeled images per class (k)")
        ax.set_ylabel(title)
        ax.set_title(f"{title} vs k (band = +-1 sd over episodes)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_dir / "learning_curves.png", dpi=110)
    print(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()
