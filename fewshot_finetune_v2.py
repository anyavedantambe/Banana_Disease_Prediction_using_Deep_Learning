"""Few-shot FINE-TUNING: does adapting the encoder with k labeled photos beat frozen features?

    python fewshot_finetune.py --manifest manifests/banana_leaf_oct28.csv --data_root /content/data/banana_leaf_small \
        --classes healthy_leaf black_and_yellow_sigatoka panama_wilt --imagenet \
        --run tanzania=/content/drive/MyDrive/banana_results/vgg16_blocks100 --ks 2 5 \
        --out_dir /content/drive/MyDrive/banana_results/fewshot_ft

SAME PROTOCOL AS fewshot.py: same group splits, same random support sets (so episodes line up one-to-one
with the earlier frozen results). Per episode it evaluates, on the same test images:
  frozen_prototype   nearest class mean of frozen embeddings (as in fewshot.py)
  frozen_logreg      logistic-regression head on frozen embeddings (as in fewshot.py)
  finetune_*         the top conv block of VGG16 (block5) + a cosine classifier, trained on the k*N support
                     images for a small FIXED number of steps (Adam, full batch, flips as augmentation)

DESIGN CHOICES
  * The classifier is initialised from the support-set class means (prototypes), so step 0 equals
    frozen_prototype exactly. Any difference afterwards is the effect of fine-tuning alone.
  * Only the top of the encoder (+ the classifier) is trained. VGG16: block5. MobileNetV3: the last two
    inverted-residual blocks and the final 1x1 convolution (cut after block 8 of 11 for Small, block 12 of 15 for
    Large), with every BatchNorm layer kept frozen. Everything below the cut is frozen, so its outputs are
    computed once for each image and each of 4 flips, then reused in every episode. That makes an episode cost
    seconds, but means the augmentation is only the four flips (no crops or color jitter).
  * Learning rate and step count are fixed in advance (--lrs, --steps_list), NOT chosen on the test images.
    If you want to choose them with data, run this script on a DIFFERENT dataset (e.g. BananaLSD), pick there,
    and apply the choice unchanged here. Several values are run side by side so the sensitivity is visible.

Outputs in <out_dir>/<manifest>_finetune/: episodes.csv, summary.txt. Needs a GPU for speed (a few seconds
per episode on a T4; my estimate, not measured on your data).
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from tensorflow import keras

import data

UPPER_LAYERS = ("block5_conv1", "block5_conv2", "block5_conv3", "block5_pool")


# ----------------------------------------------------------------------------
# helpers shared with fewshot.py (copied so this file is self-contained)
# ----------------------------------------------------------------------------
def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def group_split(y, groups, seed, min_pool, min_test, class_names, tries=300):
    n = len(class_names)
    for t in range(tries):
        sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed * 1000 + t)
        try:
            a, b = next(sgkf.split(np.zeros(len(y)), y, groups))
        except ValueError:
            continue
        pool, test = (a, b) if t % 2 == 0 else (b, a)
        cp, ct = np.bincount(y[pool], minlength=n), np.bincount(y[test], minlength=n)
        if (cp >= min_pool).all() and (ct >= min_test).all():
            return pool, test
    raise SystemExit("Could not build a valid group split. Groups per class: " +
                     ", ".join(f"{class_names[c]}: {len(set(groups[y == c]))}" for c in range(n)) +
                     ". Use a smaller --ks or --min_test.")


def episode_metrics(pred, y_test, n_classes, conf):
    correct = pred == y_test
    out = {"acc": float(correct.mean()),
           "macro_f1": float(f1_score(y_test, pred, labels=range(n_classes), average="macro", zero_division=0)),
           "acc_at_80cov": float(correct[np.argsort(-conf)[: int(np.ceil(0.8 * len(conf)))]].mean()),
           "auroc_conf": float(roc_auc_score(correct, conf)) if 0 < correct.sum() < len(correct) else np.nan}
    for c in range(n_classes):
        out[f"recall_{c}"] = float((pred[y_test == c] == c).mean())
    return out


# ----------------------------------------------------------------------------
# encoder, cached block4 features, and the trainable top
# ----------------------------------------------------------------------------
def load_encoder(source, args):
    """Returns (encoder, input size, backbone name). source: 'imagenet' (VGG16), 'imagenet:mobilenetv3_small|large',
    or the folder of a trained run (VGG16 or MobileNetV3)."""
    weights = None if args.imagenet_weights == "none" else "imagenet"
    if source == "imagenet":
        return keras.applications.VGG16(include_top=False, weights=weights,
                                        input_shape=(args.img_size, args.img_size, 3)), args.img_size, "vgg16"
    if source.startswith("imagenet:"):
        import backbones
        name = source.split(":", 1)[1]
        return backbones.get(name).build(args.img_size, weights), args.img_size, name
    import json
    run_dir = Path(source)
    saved = json.loads((run_dir / "history.json").read_text()).get("args", {}) if (run_dir / "history.json").exists() else {}
    name = saved.get("backbone", "vgg16")
    if name not in ("vgg16", "mobilenetv3_small", "mobilenetv3_large"):
        raise SystemExit(f"Unsupported backbone '{name}' (this script handles VGG16 and MobileNetV3).")
    model = keras.models.load_model(run_dir / "model.keras")
    base = next(l for l in model.layers if isinstance(l, keras.Model))
    return base, saved.get("img_size", args.img_size), name


def mobilenet_cut_tensor(base):
    """Output of the last layer of block n-3, so that the last TWO inverted-residual blocks and the final 1x1
    convolution form the trainable upper part (Small: cut after block 8 of 0..10; Large: after block 12 of 0..14)."""
    import re
    ends = {}
    for layer in base.layers:
        m = re.match(r"(expanded_conv(?:_\d+)?)", layer.name)
        if m:
            ends[m.group(1)] = layer.name  # later layers overwrite earlier ones: ends up as the block's last layer
    cut_block = len(ends) - 3
    return base.get_layer(ends[f"expanded_conv_{cut_block}"]).output


def cut_tensor(base, backbone):
    return base.get_layer("block4_pool").output if backbone == "vgg16" else mobilenet_cut_tensor(base)


def block4_features(base, df, img_size, batch=32, dtype="float32", backbone="vgg16"):
    """Encoder outputs at the cut point for each image and its 3 flips: array (4, n, h, w, channels).
    (Name kept from the VGG16 version, where the cut is block4_pool.)"""
    lower = keras.Model(base.input, cut_tensor(base, backbone))
    ds = data.make_dataset(df.assign(label="x"), ["x"], img_size=img_size, batch_size=batch,
                           training=False, backbone=backbone)
    out, i = None, 0
    for xb, _ in ds:
        variants = [xb, tf.reverse(xb, [2]), tf.reverse(xb, [1]), tf.reverse(xb, [1, 2])]
        feats = [lower(v, training=False).numpy().astype(dtype) for v in variants]
        if out is None:
            out = np.zeros((4, len(df)) + feats[0].shape[1:], dtype=dtype)
        for v in range(4):
            out[v, i:i + len(xb)] = feats[v]
        i += len(xb)
    return out


def build_upper(base, backbone="vgg16"):
    """The trainable top of the encoder, as a model that starts at the cut point."""
    if backbone == "vgg16":
        shape = base.get_layer("block4_pool").output.shape[1:]
        inp = keras.Input(shape=shape)
        x = inp
        for name in UPPER_LAYERS:
            x = base.get_layer(name)(x)
        upper = keras.Model(inp, x)
        for layer in upper.layers:
            layer.trainable = True
        return upper
    upper = keras.Model(cut_tensor(base, backbone), base.output)
    for layer in upper.layers:  # BatchNorm stays frozen: its statistics and scales are not fitted to a handful of photos
        layer.trainable = not isinstance(layer, keras.layers.BatchNormalization)
    return upper


def embed(upper, feats, batch=128):
    out = []
    for i in range(0, len(feats), batch):
        x = tf.constant(feats[i:i + batch].astype("float32"))
        out.append(tf.reduce_mean(upper(x, training=False), axis=[1, 2]).numpy())
    return np.concatenate(out)


class FineTuner:
    """Cosine classifier + block5, trained with a hand-written Adam (so state can be reset every episode)."""

    def __init__(self, upper, n_classes, dim, scale):
        self.upper, self.scale = upper, scale
        self.init_w = upper.get_weights()
        self.W = tf.Variable(tf.zeros([n_classes, dim]))
        self.tvars = list(upper.trainable_variables) + [self.W]
        self.m = [tf.Variable(tf.zeros_like(v), trainable=False) for v in self.tvars]
        self.v = [tf.Variable(tf.zeros_like(v), trainable=False) for v in self.tvars]
        self.t = tf.Variable(0.0, trainable=False)
        self.lr = tf.Variable(1e-4, trainable=False)
        self.step_fn = tf.function(self._step, reduce_retracing=True)

    def logits(self, emb, W):
        return self.scale * tf.matmul(tf.math.l2_normalize(emb, axis=1), tf.math.l2_normalize(W, axis=1), transpose_b=True)

    def _step(self, xb, yb):
        with tf.GradientTape() as tape:
            emb = tf.reduce_mean(self.upper(xb, training=False), axis=[1, 2])  # training=False: BatchNorm keeps its stored statistics (VGG16 has no such layers, so nothing changes for it)
            loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=yb, logits=self.logits(emb, self.W)))
        grads = tape.gradient(loss, self.tvars)
        self.t.assign_add(1.0)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for var, g, m, v in zip(self.tvars, grads, self.m, self.v):
            m.assign(b1 * m + (1 - b1) * g)
            v.assign(b2 * v + (1 - b2) * tf.square(g))
            m_hat = m / (1 - tf.pow(b1, self.t))
            v_hat = v / (1 - tf.pow(b2, self.t))
            var.assign_sub(self.lr * m_hat / (tf.sqrt(v_hat) + eps))
        return loss

    def reset(self, prototypes, lr):
        self.upper.set_weights(self.init_w)
        self.W.assign(prototypes.astype("float32"))
        for a in self.m + self.v:
            a.assign(tf.zeros_like(a))
        self.t.assign(0.0)
        self.lr.assign(lr)

    def train(self, sup_variants, sup_y, steps, rng):
        S = len(sup_y)
        y = tf.constant(sup_y.astype("int32"))
        losses = []
        for _ in range(steps):
            xb = tf.constant(sup_variants[rng.integers(0, 4, S), np.arange(S)])  # a random flip of each image
            losses.append(float(self.step_fn(xb, y)))
        return losses[0], losses[-1]

    def predict_probs(self, test_feats):
        return softmax(self.logits(embed(self.upper, test_feats), self.W).numpy())


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--classes", nargs="+", required=True)
    ap.add_argument("--imagenet", action="store_true", help="frozen-start ImageNet VGG16 (named 'imagenet')")
    ap.add_argument("--imagenet_mobilenet", nargs="+", choices=["small", "large"], default=[],
                    help="ImageNet MobileNetV3 small and/or large as starting encoders")
    ap.add_argument("--run", action="append", default=[], metavar="NAME=RUN_DIR")
    ap.add_argument("--organ", default="leaf")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 5])
    ap.add_argument("--episodes", type=int, default=20, help="random support sets per k per split")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--min_test", type=int, default=10)
    ap.add_argument("--lrs", type=float, nargs="+", default=[3e-6, 1e-5, 3e-5])
    ap.add_argument("--steps_list", type=int, nargs="+", default=[30])
    ap.add_argument("--scale", type=float, default=20.0, help="cosine-classifier scale (also the prototype temperature)")
    ap.add_argument("--regroup", type=int, default=None)
    ap.add_argument("--fp16", action="store_true", help="cache features in half precision (halves RAM; tiny rounding)")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--imagenet_weights", default="imagenet")
    ap.add_argument("--cm_k", type=int, default=None, help="k for the confusion matrices (default: largest k)")
    ap.add_argument("--out_dir", default="results/fewshot_ft")
    args = ap.parse_args()
    if not args.imagenet and not args.imagenet_mobilenet and not args.run:
        raise SystemExit("Choose at least one encoder: --imagenet, --imagenet_mobilenet small/large, and/or --run NAME=RUN_DIR")
    embedders = (({"imagenet": "imagenet"} if args.imagenet else {})
                 | {f"imagenet_mnv3{v}": f"imagenet:mobilenetv3_{v}" for v in args.imagenet_mobilenet}
                 | dict(r.split("=", 1) for r in args.run))

    m = pd.read_csv(args.manifest)
    m = m[m["keep"]]
    if args.organ != "all":
        m = m[m["organ"] == args.organ]
    class_names = list(args.classes)
    m = m[m["label"].isin(class_names)].reset_index(drop=True)
    if args.regroup:
        nums = m["rel_path"].map(lambda p: int(re.findall(r"\d+", Path(p).stem)[-1]))
        m["group"] = m["label"] + "|i" + (nums // args.regroup).astype(str)
    root = Path(args.data_root)
    m["path"] = [str(root / r) for r in m["rel_path"]]
    missing = [p for p in m["path"] if not Path(p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(m)} images were not found (e.g. {missing[0]}). "
                         f"Is --data_root right, and did the unzip finish in THIS session?")
    y = m["label"].map({c: i for i, c in enumerate(class_names)}).values
    groups = m["group"].values
    n = len(class_names)
    print("Classes (kept images):", {c: int((m['label'] == c).sum()) for c in class_names})
    print("Groups per class:", {c: int(m.loc[m['label'] == c, 'group'].nunique()) for c in class_names})
    cm_k = args.cm_k or max(args.ks)

    methods_ft = [(lr, st) for lr in args.lrs for st in args.steps_list]
    rows, cms = [], {}
    for name, source in embedders.items():
        t0 = time.time()
        base, img_size, backbone = load_encoder(source, args)
        print(f"\n[{name}] ({backbone}) caching features at the cut point for {len(m)} images x 4 flips ...", flush=True)
        feats = block4_features(base, m, img_size, dtype="float16" if args.fp16 else "float32", backbone=backbone)
        upper = build_upper(base, backbone)
        emb0 = embed(upper, feats[0])
        emb0n = l2(emb0)
        ft = FineTuner(upper, n, emb0.shape[1], args.scale)
        print(f"[{name}] features ready in {time.time() - t0:.0f}s; running episodes ...", flush=True)

        for r in range(args.splits):
            pool, test = group_split(y, groups, r, max(args.ks), args.min_test, class_names)
            pool_by_class = [pool[y[pool] == c] for c in range(n)]
            test_feats = feats[0][test]
            for k in args.ks:
                for e in range(args.episodes):
                    rng = np.random.default_rng(100000 * r + 100 * k + e)  # the same draws fewshot.py used
                    sup = np.concatenate([rng.choice(p, k, replace=False) for p in pool_by_class])
                    sup_y = y[sup]
                    protos = l2(np.stack([emb0n[sup][sup_y == c].mean(axis=0) for c in range(n)]))

                    def record(method, probs, extra=None):
                        pred = probs.argmax(1)
                        rows.append({"embedder": name, "method": method, "k": k, "split": r, "episode": e,
                                     **episode_metrics(pred, y[test], n, probs.max(1)), **(extra or {})})
                        cm = cms.setdefault((name, method, k), np.zeros((n, n)))
                        np.add.at(cm, (y[test], pred), 1)

                    record("frozen_prototype", softmax(args.scale * (emb0n[test] @ protos.T)))
                    clf = LogisticRegression(C=10.0, max_iter=500).fit(emb0n[sup], sup_y)
                    lp = np.zeros((len(test), n))
                    lp[:, clf.classes_] = clf.predict_proba(emb0n[test])
                    record("frozen_logreg", lp)
                    sup_variants = feats[:, sup].astype("float32")
                    for lr, st in methods_ft:
                        ft.reset(protos, lr)
                        l_start, l_end = ft.train(sup_variants, sup_y, st, np.random.default_rng(7 + e))
                        record(f"finetune_lr{lr:g}_s{st}", ft.predict_probs(test_feats),
                               {"loss_start": l_start, "loss_end": l_end})
            print(f"[{name}] split {r + 1}/{args.splits} done ({time.time() - t0:.0f}s elapsed)", flush=True)
        del feats, base, upper, ft

    ep = pd.DataFrame(rows)
    out_dir = Path(args.out_dir) / (Path(args.manifest).stem + "_finetune")
    out_dir.mkdir(parents=True, exist_ok=True)
    ep.to_csv(out_dir / "episodes.csv", index=False)

    # ---------------- summaries ----------------
    lines = [f"Few-shot FINE-TUNING on {args.manifest} | classes {class_names} | {args.splits} group splits x "
             f"{args.episodes} episodes per k | fine-tune settings (lr, steps): {methods_ft} | "
             f"majority-class share {np.bincount(y).max() / len(y):.2f}"]
    method_order = ["frozen_prototype", "frozen_logreg"] + [f"finetune_lr{lr:g}_s{st}" for lr, st in methods_ft]

    def table(metric, title):
        lines.append(f"\n{title}  (mean +- sd over episodes; columns = k labeled images per class)")
        lines.append(f"{'encoder / method':<34}" + "".join(f"{'k=' + str(k):>14}" for k in args.ks))
        for name in embedders:
            for mt in method_order:
                g = ep[(ep.embedder == name) & (ep.method == mt)]
                cells = [f"{g[g.k == k][metric].mean():.3f}+-{g[g.k == k][metric].std():.3f}" for k in args.ks]
                lines.append(f"{name + ' / ' + mt:<34}" + "".join(f"{c:>14}" for c in cells))

    table("macro_f1", "MACRO-F1")
    table("acc", "ACCURACY")
    lines.append("\nPAIRED DIFFERENCE IN MACRO-F1: fine-tuned minus frozen_prototype, same episodes "
                 "(mean | sd | share of episodes where fine-tuning won)")
    lines.append(f"{'encoder / method':<34}" + "".join(f"{'k=' + str(k):>26}" for k in args.ks))
    for name in embedders:
        base_df = ep[(ep.embedder == name) & (ep.method == "frozen_prototype")].set_index(["k", "split", "episode"])["macro_f1"]
        for mt in method_order[2:]:
            g = ep[(ep.embedder == name) & (ep.method == mt)].set_index(["k", "split", "episode"])["macro_f1"]
            d = (g - base_df).reset_index()
            cells = []
            for k in args.ks:
                dk = d[d.k == k]["macro_f1"]
                cells.append(f"{dk.mean():+.3f} | {dk.std():.3f} | {(dk > 0).mean():.2f}")
            lines.append(f"{name + ' / ' + mt:<34}" + "".join(f"{c:>26}" for c in cells))
    lines.append("\nTRAINING LOSS on the support set, start -> end (mean over episodes; if it barely falls, the "
                 "learning rate is too small to change anything)")
    for name in embedders:
        for mt in method_order[2:]:
            g = ep[(ep.embedder == name) & (ep.method == mt)]
            lines.append(f"  {name} / {mt}: {g.loss_start.mean():.3f} -> {g.loss_end.mean():.3f}")
    lines.append(f"\nPER-CLASS RECALL at k={cm_k}")
    lines.append(f"{'encoder / method':<34}" + "".join(f"{c[:16]:>18}" for c in class_names))
    for name in embedders:
        for mt in method_order:
            g = ep[(ep.embedder == name) & (ep.method == mt) & (ep.k == cm_k)]
            lines.append(f"{name + ' / ' + mt:<34}" + "".join(f"{g[f'recall_{i}'].mean():>18.3f}" for i in range(n)))
    lines.append(f"\nCONFUSION at k={cm_k} (rows = true class; each row shows where its test images went)")
    for name in embedders:
        for mt in [method_order[0]] + method_order[2:]:
            cm = cms[(name, mt, cm_k)]
            df = pd.DataFrame(cm / cm.sum(1, keepdims=True), index=[f"true {c[:20]}" for c in class_names],
                              columns=[f"-> {c[:12]}" for c in class_names])
            lines.append(f"\n{name} / {mt}\n" + df.round(2).to_string())
    text = "\n".join(lines)
    print("\n" + text)
    (out_dir / "summary.txt").write_text(text)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
