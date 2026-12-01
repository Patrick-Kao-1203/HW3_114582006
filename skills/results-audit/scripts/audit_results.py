import argparse, json, re, sys
from pathlib import Path

def strip_tex(s: str) -> str:
    s = s.strip()
    while re.search(r"\\(?:textbf|underline|texttt)\{([^{}]*)\}", s):
        s = re.sub(r"\\(?:textbf|underline|texttt)\{([^{}]*)\}", r"\1", s)
    return s

def clean_val(cell: str) -> float:
    s = strip_tex(cell).replace("$", "").strip()
    if "\\pm" in s:
        s = s.split("\\pm")[0].strip()
    return float(s)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats", default="results/summary_stats.json")
    parser.add_argument("--tex", default="paper/main.tex")
    args = parser.parse_args()

    stats = {row["config"]: row for row in json.loads(Path(args.stats).read_text(encoding="utf-8"))}
    tex = Path(args.tex).read_text(encoding="utf-8")

    m = re.search(r"\\label\{tab:main_results\}.*?\\bottomrule", tex, re.S)
    if not m:
        print("❌ Could not locate Table 1 (tab:main_results) in paper/main.tex")
        sys.exit(1)

    rows_checked, errors = 0, []
    for line in m.group(0).splitlines():
        line = line.strip()
        if not line.endswith("\\\\") or "Configuration" in line:
            continue
        parts = [p.strip() for p in line[:-2].split("&")]
        if len(parts) != 10:
            continue
        cfg_name = strip_tex(parts[0]).replace("\\_", "_")
        if cfg_name not in stats:
            errors.append(f"Unknown config in LaTeX: {cfg_name}")
            continue
        ref = stats[cfg_name]
        expected = [
            ("Valid (%)", ref["valid_rate"] * 100.0, 0.15),
            ("Coll. (%)", ref["collapse_rate"] * 100.0, 0.15),
            ("ND", ref["note_density_mean"], 0.015),
            ("H_pc", ref["pc_entropy_mean"], 0.015),
            ("SC", ref["scale_consistency_mean"], 0.002),
            ("PR", ref["pitch_range_mean"], 0.15),
            ("GC", ref["groove_consistency_mean"], 0.002),
            ("Rep_4", ref["rep_4gram_ratio_mean"], 0.002),
            ("W_1", ref["human_dist_w1"], 0.002),
        ]
        for (col_name, exp_v, tol), raw_cell in zip(expected, parts[1:]):
            got_v = clean_val(raw_cell)
            if abs(got_v - exp_v) > tol:
                errors.append(f"[{cfg_name}] {col_name}: LaTeX={got_v} vs JSON={exp_v:.4f}")
        rows_checked += 1

    if rows_checked != len(stats) or errors:
        print(f"❌ AUDIT FAILED (rows={rows_checked}/{len(stats)}):")
        for e in errors:
            print("  -", e)
        sys.exit(1)

    print(f"✅ RESULTS AUDIT PASSED: All {rows_checked} rows x 9 metrics match results/summary_stats.json")

if __name__ == "__main__":
    main()
