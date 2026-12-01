import argparse, json, sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pretty_midi
from scipy.stats import wasserstein_distance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import METRICS

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment_config.json")
    parser.add_argument("--results-csv", default="results/formal_results.csv")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--fig-dir", default="paper/figures")
    parser.add_argument("--sample-dir", default="data/sample_415")
    args = parser.parse_args()

    cfg_data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    order = ["human_gt"] + [c["name"] for c in cfg_data["configs"]]
    df = pd.read_csv(args.results_csv, dtype={"song_id": str})

    human_df = df[(df["config"] == "human_gt") & (df["valid"])]
    human_std = {m: max(human_df[m].std(), 1e-6) for m in METRICS}

    rows = []
    for cfg_name in order:
        sub = df[df["config"] == cfg_name]
        valid_sub = sub[sub["valid"]]
        row = {
            "config": cfg_name,
            "n_total": int(len(sub)),
            "valid_rate": round(float(sub["valid"].mean()), 4),
            "collapse_rate": round(float(sub["collapsed"].mean()), 4),
        }
        w_dists = []
        for m in METRICS:
            vals = valid_sub[m].dropna().values
            row[f"{m}_mean"] = round(float(np.mean(vals)), 4) if len(vals) else np.nan
            row[f"{m}_std"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
            if cfg_name != "human_gt" and len(vals):
                w_dists.append(wasserstein_distance(human_df[m].dropna().values, vals) / human_std[m])
        row["human_dist_w1"] = 0.0 if cfg_name == "human_gt" else round(float(np.mean(w_dists)), 4)
        rows.append(row)

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "summary_table.csv", index=False)
    (out_dir / "summary_stats.json").write_text(json.dumps(rows, indent=2))

    h_row = summary_df[summary_df["config"] == "human_gt"].iloc[0]

    p95 = summary_df[summary_df["config"].str.endswith("_p0.95")].copy()
    p95["T"] = p95["config"].str.extract(r"T([0-9.]+)").astype(float)
    p100 = summary_df[summary_df["config"].str.endswith("_p1.00")].copy()
    p100["T"] = p100["config"].str.extract(r"T([0-9.]+)").astype(float)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    for ax, col, title, loc in [
        (axes[0], "scale_consistency_mean", "Scale Consistency (Tonality)", "lower left"),
        (axes[1], "rep_4gram_ratio_mean",   "4-gram Repetition (Looping)", "upper right"),
        (axes[2], "human_dist_w1",          "Std. Wasserstein Dist. (Lower=Better)", "upper left"),
    ]:
        ax.plot(p95["T"], p95[col], marker="o", linewidth=2, label="top_p = 0.95 (Guardrail)")
        ax.plot(p100["T"], p100[col], marker="s", linestyle="--", linewidth=2, label="top_p = 1.00 (No Guardrail)")
        if col != "human_dist_w1":
            ax.axhline(h_row[col], color="green", linestyle=":", linewidth=1.8, label="Human GT")
        ax.set_xlabel("Temperature (T)")
        ax.set_title(title, fontsize=10.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc=loc)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_temp_guardrail.pdf")
    plt.close()

    rp_cfgs = ["T0.6_p0.95", "T0.6_p0.95_rp105", "T0.6_p0.95_rp110", "T0.6_p0.95_rp120"]
    rp_df = summary_df[summary_df["config"].isin(rp_cfgs)].copy()
    rp_df["rp"] = [1.00, 1.05, 1.10, 1.20]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    for ax, col, title, color in [
        (axes[0], "scale_consistency_mean", "Scale Consistency Drop", "#1f77b4"),
        (axes[1], "pitch_range_mean",       "Pitch Range Explosion (Semitones)", "#ff7f0e"),
        (axes[2], "collapse_rate",          "Time-Freeze Collapse Rate", "#d62728"),
    ]:
        ax.plot(rp_df["rp"], rp_df[col], marker="o", linewidth=2.2, color=color)
        if col in ["scale_consistency_mean", "pitch_range_mean"]:
            ax.axhline(h_row[col], color="green", linestyle=":", linewidth=1.8, label="Human GT")
            ax.legend(fontsize=8)
        ax.set_xticks([1.00, 1.05, 1.10, 1.20])
        ax.set_xlabel("Repetition Penalty (rp) at T=0.6")
        ax.set_title(title, fontsize=10.5)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_rep_penalty_cliff.pdf")
    plt.close()

    sample_dir = Path(args.sample_dir)
    cases = [
        ("(a) Human Ground Truth", sample_dir / "415_human.mid"),
        ("(b) Greedy (Looping Failure)", sample_dir / "415_greedy_s42.mid"),
        ("(c) T=0.6 + RepPenalty=1.2 (Tonality Collapse)", sample_dir / "415_T0.6_p0.95_rp120_s42.mid"),
        ("(d) T=1.2 + Top-p=0.95 (Recommended Sweet Spot)", sample_dir / "415_T1.2_p0.95_s42.mid"),
    ]
    if all(p.exists() for _, p in cases):
        fig, axes = plt.subplots(4, 1, figsize=(10, 7.2), sharex=True)
        fs = 20
        for ax, (title, path) in zip(axes, cases):
            pm = pretty_midi.PrettyMIDI(str(path))
            roll = pm.get_piano_roll(fs=fs)[:, :int(24 * fs)]
            ax.imshow(roll[12:120, :], aspect="auto", origin="lower", cmap="magma",
                      extent=[0, roll.shape[1] / fs, 12, 120])
            ax.axvline(x=8.0, color="cyan", linestyle="--", linewidth=1.6)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_ylabel("MIDI Pitch")
        axes[-1].set_xlabel("Time (seconds) — Prompt: 0–8s | Continuation: 8–24s")
        plt.tight_layout()
        plt.savefig(fig_dir / "fig1_pianoroll_cases.pdf")
        plt.close()

    print("✅ Regenerated summary_table.csv, summary_stats.json, and paper/figures/*.pdf")

if __name__ == "__main__":
    main()
