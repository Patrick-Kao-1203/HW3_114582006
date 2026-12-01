import subprocess, sys
from pathlib import Path

def main():
    subprocess.run([sys.executable, "scripts/02_analyze_and_plot.py"], check=True)
    expected = [
        Path("paper/figures/fig1_pianoroll_cases.pdf"),
        Path("paper/figures/fig2_temp_guardrail.pdf"),
        Path("paper/figures/fig3_rep_penalty_cliff.pdf"),
    ]
    for f in expected:
        if not f.exists() or f.stat().st_size < 1024:
            print(f"❌ Missing or empty figure: {f}")
            sys.exit(1)
    print("✅ FIGURE REGENERATION PASSED: All 3 vector PDFs verified in paper/figures/")

if __name__ == "__main__":
    main()
