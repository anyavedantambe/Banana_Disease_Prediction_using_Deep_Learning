"""Size and speed of trained models: the 'low-resource' half of the accuracy-versus-cost trade-off.

    python benchmark.py --runs vgg16=/content/drive/MyDrive/banana_results/vgg16_blocks100 \
                        mnv3small=/content/drive/MyDrive/banana_results/mnv3small_blocks100 \
        --out_dir /content/drive/MyDrive/banana_results/benchmark

For every run (a folder containing model.keras and history.json) it reports:
  * parameters (encoder and whole model) and the size of the weights stored as 32-bit floats
  * multiply-adds per image (convolution and dense layers only; activations, normalisation and pooling are ignored,
    which is a small share of the total)
  * TFLite file sizes: float32, float16, and 'dynamic int8' (weights stored in 8 bits). TFLite is the format a
    phone app would ship, so these sizes are the deployable ones
  * CPU latency for ONE image at a time, median and 90th percentile, for the Keras model and each TFLite model
  * (optional, --eval_n N) accuracy on N test images for the Keras and TFLite models, plus how often the quantised
    model agrees with the original: the accuracy cost of shrinking the model

HOW TO READ THE TIMES: they are measured on the CPU of whatever machine runs this (e.g. a Colab VM), single
thread by default. They show how the models compare WITH EACH OTHER on this machine. Absolute times on a phone
will differ, and a ranking can change on other chips, so say so in the report. Peak memory is not measured.

Needs TensorFlow's TFLite converter (included) and a TFLite interpreter: tf.lite.Interpreter, or, if your TensorFlow
no longer has it, `pip install ai-edge-litert`. The GPU is hidden on purpose: this is a CPU benchmark.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras


# ----------------------------------------------------------------------------
# model statistics
# ----------------------------------------------------------------------------
def count_macs(model):
    """Multiply-adds for one image: every Conv2D / DepthwiseConv2D (output pixels x kernel size) and Dense layer."""
    total = 0
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            total += count_macs(layer)
        elif isinstance(layer, (keras.layers.Conv2D, keras.layers.DepthwiseConv2D)):
            out_h, out_w = layer.output.shape[1:3]
            total += out_h * out_w * int(np.prod(layer.kernel.shape))
        elif isinstance(layer, keras.layers.Dense):
            total += int(np.prod(layer.kernel.shape))
    return total


def get_encoder(model):
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    return model


# ----------------------------------------------------------------------------
# TFLite
# ----------------------------------------------------------------------------
def interpreter_class():
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter
    except Exception:
        pass
    try:
        return tf.lite.Interpreter
    except Exception:
        raise SystemExit("No TFLite interpreter available. Run:  pip install ai-edge-litert")


def convert_all(model, tmp):
    """Export once, then convert three ways. Returns {name: bytes}."""
    export_dir = Path(tmp) / "saved_model"
    try:
        model.export(str(export_dir))
    except AttributeError:  # older Keras
        tf.saved_model.save(model, str(export_dir))
    out = {}
    for name in ("float32", "float16", "dynamic_int8"):
        conv = tf.lite.TFLiteConverter.from_saved_model(str(export_dir))
        if name != "float32":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
        if name == "float16":
            conv.target_spec.supported_types = [tf.float16]
        out[name] = conv.convert()
    return out


def make_runner(content, threads):
    interp = interpreter_class()(model_content=content, num_threads=threads)
    interp.allocate_tensors()
    inp, outp = interp.get_input_details()[0], interp.get_output_details()[0]

    def run(x):
        interp.set_tensor(inp["index"], x.astype(inp["dtype"]))
        interp.invoke()
        return interp.get_tensor(outp["index"])
    return run, tuple(inp["shape"])


def time_ms(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 90))


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME=RUN_DIR")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads for every timing (1 = most comparable)")
    ap.add_argument("--repeats", type=int, default=30, help="timed runs per model")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--eval_n", type=int, default=0, help="test images for the accuracy-after-quantization check (0 = skip)")
    ap.add_argument("--data_root", default=None, help="needed with --eval_n: folder the split's rel_path values are relative to")
    ap.add_argument("--splits_csv", default="splits/splits_blocks100.csv",
                    help="used with --eval_n for runs that have no split_used.csv of their own (older runs)")
    ap.add_argument("--out_dir", default="results/benchmark")
    args = ap.parse_args()

    try:
        tf.config.set_visible_devices([], "GPU")  # a CPU benchmark
    except RuntimeError:
        pass
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    rows = []
    eval_rows = []
    for item in args.runs:
        name, run_dir = item.split("=", 1)
        run_dir = Path(run_dir)
        saved = json.loads((run_dir / "history.json").read_text()).get("args", {}) if (run_dir / "history.json").exists() else {}
        img_size = saved.get("img_size", 224)
        backbone = saved.get("backbone", "vgg16")
        print(f"\n[{name}] backbone {backbone}, input {img_size}x{img_size}: loading and converting ...", flush=True)
        model = keras.models.load_model(run_dir / "model.keras")
        enc = get_encoder(model)
        macs = count_macs(model)
        row = {"model": name, "backbone": backbone, "input": img_size,
               "encoder_params_M": enc.count_params() / 1e6, "total_params_M": model.count_params() / 1e6,
               "weights_float32_MB": model.count_params() * 4 / 1e6, "GMACs_per_image": macs / 1e9}

        with tempfile.TemporaryDirectory() as tmp:
            tflite = convert_all(model, tmp)
        for k, b in tflite.items():
            row[f"tflite_{k}_MB"] = len(b) / 1e6

        x = np.random.default_rng(0).uniform(0, 255, (1, img_size, img_size, 3)).astype("float32")
        keras_fn = tf.function(lambda t: model(t, training=False))
        xt = tf.constant(x)
        med, p90 = time_ms(lambda: keras_fn(xt).numpy(), args.warmup, args.repeats)
        row["keras_ms_median"], row["keras_ms_p90"] = med, p90
        runners = {}
        for k, b in tflite.items():
            run, shape = make_runner(b, args.threads)
            runners[k] = run
            med, p90 = time_ms(lambda run=run: run(x), args.warmup, args.repeats)
            row[f"tflite_{k}_ms_median"], row[f"tflite_{k}_ms_p90"] = med, p90
        rows.append(row)
        print(f"[{name}] done: {row['encoder_params_M']:.2f} M encoder params, {row['GMACs_per_image']:.3f} GMACs, "
              f"TFLite int8 {row['tflite_dynamic_int8_MB']:.1f} MB, TFLite float32 median {row['tflite_float32_ms_median']:.1f} ms", flush=True)

        if args.eval_n:
            if not args.data_root:
                raise SystemExit("--eval_n needs --data_root")
            import data  # lazy: only for the optional accuracy check
            split_file = run_dir / "split_used.csv"
            if not split_file.exists():
                split_file = Path(args.splits_csv)
            if not split_file.exists():
                raise SystemExit(f"No split file for {name}: {run_dir / 'split_used.csv'} and {args.splits_csv} are both missing. "
                                 f"Run from the repo folder or pass --splits_csv.")
            split = pd.read_csv(split_file)
            test = split[split["split"] == "test"]
            classes = saved.get("classes")
            class_names = (classes.split(",") if isinstance(classes, str) else list(classes)) if classes else sorted(split["label"].unique())
            test = test[test["label"].isin(class_names)]
            test = test.sample(min(args.eval_n, len(test)), random_state=0).reset_index(drop=True)
            test["path"] = [str(Path(args.data_root) / r) for r in test["rel_path"]]
            ds = data.make_dataset(test, class_names, img_size=img_size, batch_size=16, training=False, backbone=backbone)
            imgs = np.concatenate([b[0].numpy() for b in ds])
            y = test["label"].map({c: i for i, c in enumerate(class_names)}).values
            keras_p = softmax(model.predict(imgs, verbose=0))
            from sklearn.metrics import f1_score
            ref_pred = keras_p.argmax(1)
            eval_rows.append({"model": name, "format": "keras_float32", "n": len(y), "accuracy": float((ref_pred == y).mean()),
                              "macro_f1": float(f1_score(y, ref_pred, average="macro")), "agrees_with_keras": 1.0,
                              "mean_abs_prob_diff": 0.0})
            for k, run in runners.items():
                p = softmax(np.concatenate([run(imgs[i:i + 1]) for i in range(len(imgs))]))
                pred = p.argmax(1)
                eval_rows.append({"model": name, "format": f"tflite_{k}", "n": len(y), "accuracy": float((pred == y).mean()),
                                  "macro_f1": float(f1_score(y, pred, average="macro")),
                                  "agrees_with_keras": float((pred == ref_pred).mean()),
                                  "mean_abs_prob_diff": float(np.abs(p - keras_p).mean())})
        del model

    df = pd.DataFrame(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "benchmark.csv", index=False)
    lines = [f"Benchmark | CPU threads: {args.threads} | {args.repeats} timed runs per model, one image at a time",
             "", "SIZE AND COMPUTE",
             f"{'model':<20}{'encoder M params':>18}{'GMACs/image':>13}{'fp32 weights MB':>17}{'TFLite fp32 MB':>16}{'fp16 MB':>9}{'int8 MB':>9}"]
    for r in rows:
        lines.append(f"{r['model']:<20}{r['encoder_params_M']:>18.2f}{r['GMACs_per_image']:>13.3f}{r['weights_float32_MB']:>17.1f}"
                     f"{r['tflite_float32_MB']:>16.1f}{r['tflite_float16_MB']:>9.1f}{r['tflite_dynamic_int8_MB']:>9.1f}")
    lines += ["", "LATENCY, ONE IMAGE, median [90th percentile] in milliseconds",
              f"{'model':<20}{'Keras fp32':>16}{'TFLite fp32':>16}{'TFLite fp16':>16}{'TFLite int8':>16}"]
    for r in rows:
        def cell(prefix):
            return f"{r[prefix + '_ms_median']:.1f} [{r[prefix + '_ms_p90']:.1f}]"
        lines.append(f"{r['model']:<20}{cell('keras'):>16}{cell('tflite_float32'):>16}{cell('tflite_float16'):>16}{cell('tflite_dynamic_int8'):>16}")
    if len(rows) > 1:
        base = rows[0]
        lines += ["", f"RELATIVE TO '{base['model']}' (first run listed)"]
        for r in rows[1:]:
            lines.append(f"  {r['model']}: {base['encoder_params_M'] / r['encoder_params_M']:.1f}x fewer encoder params, "
                         f"{base['GMACs_per_image'] / r['GMACs_per_image']:.1f}x fewer multiply-adds, "
                         f"{base['tflite_dynamic_int8_MB'] / r['tflite_dynamic_int8_MB']:.1f}x smaller int8 file, "
                         f"{base['tflite_float32_ms_median'] / r['tflite_float32_ms_median']:.1f}x faster (TFLite fp32 median on this CPU)")
    if eval_rows:
        ev = pd.DataFrame(eval_rows)
        ev.to_csv(out_dir / "quantization_accuracy.csv", index=False)
        lines += ["", f"ACCURACY AFTER CONVERSION on the same {eval_rows[0]['n']} test images (agreement = share of images whose predicted class "
                      f"matches the original Keras model)",
                  f"{'model / format':<36}{'accuracy':>10}{'macro-F1':>10}{'agreement':>11}{'mean |dProb|':>14}"]
        for r in eval_rows:
            lines.append(f"{r['model'] + ' / ' + r['format']:<36}{r['accuracy']:>10.3f}{r['macro_f1']:>10.3f}"
                         f"{r['agrees_with_keras']:>11.3f}{r['mean_abs_prob_diff']:>14.4f}")
        lines.append("A nonzero mean probability difference means confidence thresholds tuned on the original model need re-checking.")
    text = "\n".join(lines)
    print("\n" + text)
    (out_dir / "summary.txt").write_text(text)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
