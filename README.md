# Decoding Strategies in Symbolic MIDI Generation

Official reproducible repository for **"When Does Sampling Break Musicality? An Empirical Recipe for Decoding Strategies in Symbolic MIDI Generation."**

## Repository Structure
- `configs/experiment_config.json`: Fixed POP909 song IDs (`seed=2026`), 12 decoding configurations, and random seeds (`[42, 123, 2026]`).
- `src/decoding.py`: Triplet-aware temperature scaling, nucleus (`top-p`) truncation, note-slot repetition penalty, and the 400-note time-freeze safety cutoff.
- `src/metrics.py`: Six objective musicality metrics and standardized 1D Wasserstein distance ($W_1$).
- `scripts/01_run_inference.py`: Full inference pipeline generating all 680 AI continuations (`stanford-crfm/music-small-800k`) on POP909.
- `scripts/02_analyze_and_plot.py`: CPU-only deterministic script that regenerates `results/summary_table.csv`, `results/summary_stats.json`, and all vector PDFs in `paper/figures/`.
- `skills/`: Three invocable Agent Skills (`results-audit`, `regen-figures`, `citation-claim-check`).

## Quick Reproduction (CPU, < 5 Seconds)
~~~bash
pip install -r requirements.txt
python scripts/02_analyze_and_plot.py
~~~

## Full End-to-End Inference Reproduction (GPU Recommended)
~~~bash
git clone --depth 1 https://github.com/music-x-lab/POP909-Dataset.git data/POP909-Dataset
python scripts/01_run_inference.py --config configs/experiment_config.json
python scripts/02_analyze_and_plot.py
~~~

## Agent Skills Verification
~~~bash
python skills/results-audit/scripts/audit_results.py
python skills/regen-figures/scripts/regen_figures.py
python skills/citation-claim-check/scripts/check_citations.py
~~~
