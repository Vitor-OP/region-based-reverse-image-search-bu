#!/usr/bin/env python3
"""Generate every figure in results/figures/ from the run outputs.

F1: bar chart - mAP (medium) on both datasets, baseline vs improvement
    vs whole-image ablation, exact search.
F2: ANN ablation - mAP (medium) and latency vs index/bits/probe.
F3: incremental simulation - mAP, database size, per-day add time and
    query latency over simulated days.
F4: rebuild vs incremental cost (LSH vs HNSW vs Flat) at final day.
F5: IDF beta sweep (mAP vs beta on the tuning split and report set).
F6: qualitative retrieval examples (query crop, top-4 retrievals,
    baseline vs improved) - requires retrievals.csv dumps.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


plt.rcParams.update({"figure.dpi": 150, "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.3})


def read_runs(results_root, fname="metrics.csv"):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_root, "runs", "*", fname))):
        df = pd.read_csv(path)
        df.insert(0, "run", os.path.basename(os.path.dirname(path)))
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def fig_f1(all_runs, out):
    df = all_runs[(all_runs["index"] == "flat") &
                  (all_runs["protocol"] == "medium")]
    if not len(df):
        return False
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, ds in zip(axes, ["roxford5k_dist", "rparis6k_dist"]):
        sub = df[df["dataset"] == ds]
        labels, vals = [], []
        for r, row in sub.iterrows():
            labels.append(row["run"].replace("_" + ds.split("_")[0], ""))
            vals.append(row["mAP"])
        ax.bar(labels, vals, color="#3b6ea5")
        ax.set_title(ds)
        ax.set_ylabel("mAP (Medium)")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "F1_mAP_baseline_vs_improvement.png"))
    plt.close(fig)
    return True


def fig_f2(all_runs, out):
    lsh = all_runs[all_runs["index"].isin(["lsh", "hnsw"])]
    if not len(lsh):
        return False
    lsh = lsh[lsh["protocol"] == "medium"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for (ds, sub), ax in zip(lsh.groupby("dataset"), axes):
        key = sub.apply(
            lambda r: f"{r['index']}:b{int(r['nbits']) if r['index']=='lsh' else ''}p{r['probe']}",
            axis=1)
        ax.bar(key, sub["mAP"], color="#a53b5b")
        ax.set_title(f"{ds} (LSH/HNSW vs exact)")
        ax.set_ylabel("mAP (Medium)")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "F2_ann_ablation.png"))
    plt.close(fig)
    return True


def fig_f3(results_root, out):
    evals = sorted(glob.glob(os.path.join(results_root, "runs", "*",
                                          "incremental_eval.csv")))
    costs = sorted(glob.glob(os.path.join(results_root, "runs", "*",
                                          "incremental_cost.csv")))
    if not evals:
        return False
    runs = [os.path.basename(os.path.dirname(p)) for p in evals]
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.6), sharex=True)
    (ax_map, ax_db), (ax_add, ax_lat) = axes
    for run in runs:
        df = pd.read_csv(os.path.join(results_root, "runs", run,
                                      "incremental_eval.csv"))
        med = df[df["protocol"] == "medium"]
        ax_map.plot(med["day"], med["mAP"], marker=".", label=run)
    ax_map.set_ylabel("mAP (Medium)")
    ax_map.set_title("retrieval quality")
    ax_map.legend(fontsize=7)
    # Database size is identical across runs (same simulation), plot once.
    db = pd.read_csv(os.path.join(results_root, "runs", runs[0],
                                  "incremental_eval.csv"))
    db = db.drop_duplicates("day")
    ax_db.plot(db["day"], db["db_size"], color="#444444")
    ax_db.set_ylabel("images in index")
    ax_db.set_title("database growth")
    for run in runs:
        df = pd.read_csv(os.path.join(results_root, "runs", run,
                                      "incremental_cost.csv"))
        ax_add.plot(df["day"], df["ann_add_seconds"], marker="x",
                    linestyle="--", label=run)
    ax_add.set_ylabel("LSH add seconds/day")
    ax_add.set_title("per-day ingest cost")
    ax_add.annotate("day-0 bootstrap (30%)", xy=(0, 2.0), xytext=(3, 1.7),
                    fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax_add.legend(fontsize=7)
    for run in runs:
        df = pd.read_csv(os.path.join(results_root, "runs", run,
                                      "incremental_cost.csv"))
        lat = df[df["ann_query_ms_mean"].notna()]
        ax_lat.plot(lat["day"], lat["ann_query_ms_mean"], marker=".",
                    label=run)
    ax_lat.set_ylabel("query latency (ms, mean)")
    ax_lat.set_title("sampled query latency")
    ax_lat.legend(fontsize=7)
    for ax in (ax_add, ax_lat):
        ax.set_xlabel("simulated day")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "F3_incremental.png"))
    plt.close(fig)
    return True


def fig_f4(results_root, out):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_root, "runs", "*",
                                              "rebuild_vs_incremental.csv"))):
        df = pd.read_csv(path)
        df.insert(0, "run", os.path.basename(os.path.dirname(path)))
        rows.append(df)
    if not rows:
        return False
    df = pd.concat(rows, ignore_index=True)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = range(len(df))
    ax.bar([i - 0.2 for i in x], df["incremental_total_seconds"], width=0.4,
           label="incremental adds")
    ax.bar([i + 0.2 for i in x], df["rebuild_from_scratch_seconds"], width=0.4,
           label="rebuild from scratch")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["run"], rotation=30)
    ax.set_ylabel("seconds (final index)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "F4_rebuild_vs_incremental.png"))
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="results")
    args = ap.parse_args()
    out = os.path.join(args.results_root, "figures")
    os.makedirs(out, exist_ok=True)
    all_runs = read_runs(args.results_root)
    made = [f(all_runs, out) for f in (fig_f1, fig_f2)]
    made.append(fig_f3(args.results_root, out))
    made.append(fig_f4(args.results_root, out))
    print("figures generated:", [n for n, m in zip(["F1", "F2", "F3", "F4"], made) if m])


if __name__ == "__main__":
    main()
