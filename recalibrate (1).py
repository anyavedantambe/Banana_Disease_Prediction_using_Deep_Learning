"""How many LOCAL photos does it take to fix the healthy-vs-diseased alarm level?

    python recalibrate.py --stem banana_leaf \
        --runs vgg16=/content/drive/MyDrive/banana_results/vgg16_blocks100 \
               mnv3small=/content/drive/MyDrive/banana_results/mnv3small_blocks100 \
        --out_dir /content/drive/MyDrive/banana_results/recalibrate

Uses the predictions saved by cross_dataset_eval.py (<run_dir>/cross_dataset/<stem>_predictions.csv): no GPU,
no images, no retraining. Each image is scored by its probability of 'healthy', turned into a logit so that
midpoints between scores are meaningful. A photo is called healthy when its score is at or above a threshold.

THRESHOLD RULES (all but the first two use k labeled photos from the new dataset):
  default_argmax        the model's own call (its most probable class); needs no local photos
  p_half                call healthy when P(healthy) >= 0.5; needs no local photos
  healthy_only          sets the threshold so that --healthy_keep (default 95%) of the k local HEALTHY photos
                        are called healthy. Needs only healthy photos, which are the easy ones to take
  both_classes          the threshold that best separates k healthy from k diseased local photos
  oracle_test           the best possible threshold, chosen on the TEST photos: an upper bound a real user can't
                        reach, shown only as a reference line

PROTOCOL: photos are split into a pool and a test set by photo GROUP (session), so the local photos never share a
session with the test photos; repeated for --splits random splits; per split, --episodes random draws of the k
local photos. Metrics on the test photos: healthy recall (healthy called healthy), diseased recall (diseased
called diseased, i.e. anything not healthy), their average (balanced accuracy), and the binary macro-F1
(the average of the F1 scores of the healthy and the diseased class).

CAUTIONS: the labeled photos are assumed correct; 'diseased' lumps every non-healthy class together; small
datasets give coarse numbers (see the printed test-set sizes); episodes within one split share the same test
photos, so the splits, not the episodes, are the real replicates.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def group_split(is_dis, groups, seed, min_pool, min_test, tries=300):
    """Split into (pool, test) by group; each side needs enough healthy AND diseased photos."""
    y = is_dis.astype(int)
    for t in range(tries):
        sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed * 1000 + t)
        try:
            a, b = next(sgkf.split(np.zeros(len(y)), y, groups))
        except ValueError:
            continue
        pool, test = (a, b) if t % 2 == 0 else (b, a)
        cp, ct = np.bincount(y[pool], minlength=2), np.bincount(y[test], minlength=2)
        if (cp >= min_pool).all() and (ct >= min_test).all():
            return pool, test
    raise SystemExit(
        f"Could not build a group split with >= {min_pool} healthy and diseased photos in the pool and >= {min_test} "
        f"in the test set. Groups: healthy {len(set(groups[y == 0]))}, diseased {len(set(groups[y == 1]))}. "
        f"Try smaller --ks or --min_test.")


def best_thresholds(z_h, z_d):
    """All thresholds that maximise balanced accuracy when 'healthy' means score >= t; returns (their median, the accuracy)."""
    allz = np.unique(np.concatenate([z_h, z_d]))
    cands = np.concatenate([[allz[0] - 1], (allz[:-1] + allz[1:]) / 2, [allz[-1] + 1]])
    zh, zd = np.sort(z_h), np.sort(z_d)
    h_rec = 1 - np.searchsorted(zh, cands, side="left") / len(zh)      # share of healthy with z >= t
    d_rec = np.searchsorted(zd, cands, side="left") / len(zd)          # share of diseased with z < t
    bal = (h_rec + d_rec) / 2
    best = bal.max()
    return float(np.median(cands[np.isclose(bal, best)])), float(best)


def evaluate(pred_healthy, test_h_idx, test_d_idx):
    hh = int(pred_healthy[test_h_idx].sum())        # healthy called healthy
    hd = int((~pred_healthy[test_h_idx]).sum())     # healthy called diseased (false alarm)
    dd = int((~pred_healthy[test_d_idx]).sum())     # diseased called diseased
    dh = int(pred_healthy[test_d_idx].sum())        # diseased called healthy (missed)
    hr, dr = hh / (hh + hd), dd / (dd + dh)
    f1_h = 2 * hh / (2 * hh + dh + hd) if (2 * hh + dh + hd) else 0.0   # F1 of the 'healthy' class
    f1_d = 2 * dd / (2 * dd + hd + dh) if (2 * dd + hd + dh) else 0.0   # F1 of the 'diseased' class
    return {"healthy_recall": hr, "diseased_recall": dr, "balanced_acc": (hr + dr) / 2,
            "f1_healthy": f1_h, "f1_diseased": f1_d, "macro_f1": (f1_h + f1_d) / 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME=RUN_DIR")
    ap.add_argument("--stem", required=True, help="predictions file stem, e.g. banana_leaf or bananalsd")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--min_test", type=int, default=10)
    ap.add_argument("--healthy_label", default="healthy")
    ap.add_argument("--healthy_keep", type=float, default=0.95, help="healthy_only rule: share of local healthy photos kept")
    ap.add_argument("--date", default=None, help="only photos whose file name contains this date, e.g. 20241028")
    ap.add_argument("--out_dir", default="results/recalibrate")
    args = ap.parse_args()

    dfs = {}
    for item in args.runs:
        name, run_dir = item.split("=", 1)
        f = Path(run_dir) / "cross_dataset" / f"{args.stem}_predictions.csv"
        if not f.exists():
            raise SystemExit(f"{f} not found. Run cross_dataset_eval.py for this run and manifest first.")
        dfs[name] = pd.read_csv(f).sort_values("rel_path").reset_index(drop=True)
    first = next(iter(dfs.values()))
    for name, d in dfs.items():
        if list(d["rel_path"]) != list(first["rel_path"]):
            raise SystemExit(f"Run '{name}' was scored on a different set of images than the others.")
    keep = np.ones(len(first), bool) if not args.date else first["rel_path"].str.contains(args.date).values
    if keep.sum() == 0:
        raise SystemExit(f"No photos match --date {args.date}")
    first = first[keep].reset_index(drop=True)
    is_h = (first["label"] == args.healthy_label).values
    is_dis = ~is_h
    groups = first["group"].values
    print(f"Photos: {int(is_h.sum())} healthy, {int(is_dis.sum())} diseased "
          f"({first.loc[is_dis, 'label'].value_counts().to_dict()}), {len(set(groups))} groups"
          + (f", only date {args.date}" if args.date else ""))

    score = {n: logit(d[keep][f"p_{args.healthy_label}"].values) for n, d in dfs.items()}
    default_pred = {n: (d[keep]["pred"] == args.healthy_label).values for n, d in dfs.items()}

    rows = []
    sizes = []
    for r in range(args.splits):
        pool, test = group_split(is_dis, groups, r, max(args.ks), args.min_test)
        pool_h, pool_d = pool[is_h[pool]], pool[is_dis[pool]]
        test_h, test_d = test[is_h[test]], test[is_dis[test]]
        sizes.append((len(test_h), len(test_d)))
        oracle = {n: best_thresholds(score[n][test_h], score[n][test_d])[0] for n in dfs}
        for k in args.ks:
            for e in range(args.episodes):
                rng = np.random.default_rng(100000 * r + 100 * k + e)
                sup_h = rng.choice(pool_h, k, replace=False)
                sup_d = rng.choice(pool_d, k, replace=False)
                for n in dfs:
                    z = score[n]
                    t_h = np.quantile(z[sup_h], 1 - args.healthy_keep)          # keep most local healthy photos healthy
                    t_b = best_thresholds(z[sup_h], z[sup_d])[0]                # best split of local healthy vs diseased
                    rules = {"default_argmax": default_pred[n],
                             "p_half": z >= 0.0,
                             "healthy_only": z >= t_h,
                             "both_classes": z >= t_b,
                             "oracle_test": z >= oracle[n]}
                    for rule, pred in rules.items():
                        rows.append({"run": n, "rule": rule, "k": k, "split": r, "episode": e,
                                     **evaluate(pred, test_h, test_d)})
    ep = pd.DataFrame(rows)
    out_dir = Path(args.out_dir) / (args.stem + (f"_{args.date}" if args.date else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    ep.to_csv(out_dir / "episodes.csv", index=False)

    sz = np.array(sizes)
    lines = [f"Threshold recalibration on {args.stem}" + (f" (date {args.date})" if args.date else "") +
             f" | {args.splits} group splits x {args.episodes} draws per k | test photos per split: "
             f"{sz[:, 0].mean():.0f} healthy, {sz[:, 1].mean():.0f} diseased on average"]
    rule_order = ["default_argmax", "p_half", "healthy_only", "both_classes", "oracle_test"]

    lines.append("\nBALANCED ACCURACY (mean of healthy recall and diseased recall; mean +- sd over draws; columns = k local photos "
                 "per class; the first, second and last rows don't use k)")
    lines.append(f"{'run / rule':<30}" + "".join(f"{'k=' + str(k):>14}" for k in args.ks))
    for n in dfs:
        for rule in rule_order:
            g = ep[(ep.run == n) & (ep.rule == rule)]
            cells = [f"{g[g.k == k].balanced_acc.mean():.3f}+-{g[g.k == k].balanced_acc.std():.3f}" for k in args.ks]
            lines.append(f"{n + ' / ' + rule:<30}" + "".join(f"{c:>14}" for c in cells))
    lines.append("\nMACRO-F1 (binary: F1 of 'healthy' and F1 of 'diseased', averaged; mean +- sd over draws). NOT comparable with the "
                 "3-class macro-F1 used elsewhere, and lowered by false alarms when healthy photos outnumber diseased ones")
    lines.append(f"{'run / rule':<30}" + "".join(f"{'k=' + str(k):>14}" for k in args.ks))
    for n in dfs:
        for rule in rule_order:
            g = ep[(ep.run == n) & (ep.rule == rule)]
            cells = [f"{g[g.k == k].macro_f1.mean():.3f}+-{g[g.k == k].macro_f1.std():.3f}" for k in args.ks]
            lines.append(f"{n + ' / ' + rule:<30}" + "".join(f"{c:>14}" for c in cells))
    k_show = 5 if 5 in args.ks else args.ks[len(args.ks) // 2]
    lines.append(f"\nWHAT EACH RULE COSTS at k={k_show} (healthy recall = healthy leaves NOT falsely alarmed; diseased recall = sick leaves caught)")
    lines.append(f"{'run / rule':<30}{'healthy recall':>16}{'diseased recall':>17}{'balanced':>11}{'macro-F1':>10}")
    for n in dfs:
        for rule in rule_order:
            g = ep[(ep.run == n) & (ep.rule == rule) & (ep.k == k_show)]
            lines.append(f"{n + ' / ' + rule:<30}{g.healthy_recall.mean():>9.3f}+-{g.healthy_recall.std():.3f}"
                         f"{g.diseased_recall.mean():>10.3f}+-{g.diseased_recall.std():.3f}{g.balanced_acc.mean():>11.3f}{g.macro_f1.mean():>10.3f}")
    text = "\n".join(lines)
    print("\n" + text)
    (out_dir / "summary.txt").write_text(text)

    fig, axes = plt.subplots(1, len(dfs), figsize=(5.2 * len(dfs), 4), squeeze=False, sharey=True)
    for ax, n in zip(axes[0], dfs):
        for rule, style in (("healthy_only", "o-"), ("both_classes", "s-")):
            g = ep[(ep.run == n) & (ep.rule == rule)].groupby("k").balanced_acc.agg(["mean", "std"])
            ax.plot(g.index, g["mean"], style, label=rule)
            ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], alpha=0.12)
        for rule, color in (("default_argmax", "gray"), ("oracle_test", "green")):
            ax.axhline(ep[(ep.run == n) & (ep.rule == rule)].balanced_acc.mean(), color=color, ls="--", label=rule)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(args.ks)
        ax.set_xticklabels(args.ks)
        ax.set_xlabel("local labeled photos per class (k)")
        ax.set_title(n)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("balanced accuracy (healthy vs diseased)")
    axes[0][0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_dir / "recalibration_curves.png", dpi=110)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
