"""Build the report's few-shot table and figure (LaTeX) from a fewshot.py run.

    python latex_fewshot_tables.py \
        --episodes /content/drive/MyDrive/banana_results/fewshot/banana_leaf/episodes.csv \
        --dataset BBLD --out bbld_mobilenet.tex

It reads episodes.csv (one row per episode, written by fewshot.py) and prints two LaTeX blocks in the same style as the
BananaLSD ones in the report:
  1. a table of macro-F1, MobileNetV3 Small encoders, both classifiers, mean +- standard deviation over all episodes
     (the same pooling that fewshot.py uses for summary.txt)
  2. a pgfplots figure of macro-F1 against k with the logistic-regression classifier, for the four encoders
     (VGG16 and MobileNetV3, ImageNet and Tanzania), skipping any encoder that is not in the file.

The run must have used the MobileNetV3 embedders, e.g. fewshot.py ... --imagenet --imagenet_mobilenet small
--run tanzania=<vgg16 run> --run mnv3small=<mobilenet run>. Embedder names are the ones fewshot.py wrote; override them
with the --name_* options if you named yours differently. Nothing is invented: a missing encoder or k is simply left out.
"""
import argparse
import math
from pathlib import Path

import pandas as pd

WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True, help="episodes.csv written by fewshot.py")
    ap.add_argument("--dataset", required=True, help="name used in the captions, e.g. BBLD")
    ap.add_argument("--label", default=None, help="suffix for the LaTeX labels (default: lower-case dataset name)")
    ap.add_argument("--out", default=None, help="also write the LaTeX to this file")
    ap.add_argument("--name_mn_imagenet", default="imagenet_mnv3small")
    ap.add_argument("--name_mn_tanzania", default="mnv3small")
    ap.add_argument("--name_vgg_imagenet", default="imagenet")
    ap.add_argument("--name_vgg_tanzania", default="tanzania")
    args = ap.parse_args()
    suffix = args.label or args.dataset.lower()

    ep = pd.read_csv(args.episodes)
    need = {"embedder", "clf", "k", "split", "episode", "macro_f1"}
    if not need <= set(ep.columns):
        raise SystemExit(f"{args.episodes} lacks columns {sorted(need - set(ep.columns))}; is it a fewshot.py episodes.csv?")
    ks = sorted(ep["k"].unique())
    n_splits, n_episodes = ep["split"].nunique(), ep["episode"].nunique()
    n_classes = len([c for c in ep.columns if c.startswith("recall_")])
    cls_text = f" ({WORDS.get(n_classes, n_classes)} classes)" if n_classes else ""
    g = ep.groupby(["embedder", "clf", "k"]).macro_f1.agg(["mean", "std"])

    have = set(ep["embedder"].unique())
    for key, nm in (("MobileNetV3 ImageNet", args.name_mn_imagenet), ("MobileNetV3 Tanzania", args.name_mn_tanzania)):
        if nm not in have:
            raise SystemExit(f"Embedder '{nm}' ({key}) is not in {args.episodes}. Found: {sorted(have)}. "
                             f"Run fewshot.py with the MobileNetV3 embedders, or pass the right --name_* option.")

    def cell(emb, clf, k):
        if (emb, clf, k) not in g.index:
            return "--"
        m, s = g.loc[(emb, clf, k)]
        return f"{m:.3f} $\\pm$ {s:.3f}"

    rows = [("ImageNet + logistic regression", args.name_mn_imagenet, "logreg"), ("ImageNet + prototype", args.name_mn_imagenet, "prototype"),
            ("Tanzania + logistic regression", args.name_mn_tanzania, "logreg"), ("Tanzania + prototype", args.name_mn_tanzania, "prototype")]
    body = "Embedder + classifier & " + " & ".join(f"$k={k}$" for k in ks) + " \\\\\n\\midrule\n"
    for name, emb, clf in rows:
        body += f"{name} & " + " & ".join(cell(emb, clf, k) for k in ks) + " \\\\\n"
    table = ("\\begin{table}[ht]\n\\centering\\small\n\\resizebox{\\textwidth}{!}{%\n"
             f"\\begin{{tabular}}{{l{'c' * len(ks)}}}\n\\toprule\n{body}\\bottomrule\n\\end{{tabular}}}}\n"
             f"\\caption{{Experiment 4: macro-F1 on {args.dataset}{cls_text}, MobileNetV3 Small encoders (0.94 M parameters), "
             f"mean $\\pm$ standard deviation over {n_splits} group splits $\\times$ {n_episodes} episodes.}}\n"
             f"\\label{{tab:fs_mn_{suffix}}}\n\\end{{table}}")

    curves = [("VGG16, Tanzania", args.name_vgg_tanzania, "blue", "square*", ""), ("VGG16, ImageNet", args.name_vgg_imagenet, "blue", "square", ", dashed"),
              ("MobileNetV3 Small, Tanzania", args.name_mn_tanzania, "red", "triangle*", ""), ("MobileNetV3 Small, ImageNet", args.name_mn_imagenet, "red", "triangle", ", dashed")]
    plots, lows, highs, missing = "", [], [], []
    for label, emb, color, mark, dash in curves:
        pts = [(k, g.loc[(emb, "logreg", k), "mean"]) for k in ks if (emb, "logreg", k) in g.index]
        if not pts:
            missing.append(label)
            continue
        lows += [v for _, v in pts]; highs += [v for _, v in pts]
        coords = " ".join(f"({k},{v:.3f})" for k, v in pts)
        plots += f"\\addplot[color={color}, mark={mark}, thick{dash}] coordinates {{{coords}}};\n\\addlegendentry{{{label}}}\n"
    ymin = math.floor((min(lows) - 0.04) * 20) / 20
    ymax = math.ceil((max(highs) + 0.04) * 20) / 20
    xt = ",".join(str(k) for k in ks)
    figure = ("\\begin{figure}[ht]\n\\centering\n\\begin{tikzpicture}\n"
              f"\\begin{{axis}}[width=0.8\\textwidth, height=5cm, xmode=log, xtick={{{xt}}}, xticklabels={{{xt}}}, minor x tick num=0,\n"
              f"  xlabel={{labeled photos per class ($k$)}}, ylabel={{macro-F1}}, ymin={ymin:.2f}, ymax={ymax:.2f}, grid=major, legend pos=south east, legend cell align=left,\n"
              "  legend style={font=\\small}]\n" + plots + "\\end{axis}\n\\end{tikzpicture}\n"
              f"\\caption{{Few-shot macro-F1 on {args.dataset}{cls_text} with a logistic-regression classifier on frozen embeddings, for the four encoders.}}\n"
              f"\\label{{fig:curves_{suffix}}}\n\\end{{figure}}")
    text = "% ---- table ----\n" + table + "\n\n% ---- figure ----\n" + figure + "\n"
    print(text)
    if missing:
        print("% NOTE: not in the file, so left out of the figure: " + ", ".join(missing))
    if args.out:
        Path(args.out).write_text(text)
        print(f"% written to {args.out}")


if __name__ == "__main__":
    main()
