# Decoding Trade-Offs and Note-Budget Failures in Symbolic MIDI Continuation

Official reproducible repository for **"Decoding Trade-Offs and Note-Budget Failures in Symbolic MIDI Continuation: An Empirical Case Study of an Arrival-Time Transformer."**

## Repository Structure
- `configs/experiment_config.json`: Fixed POP909 song IDs (`seed=2026`), 12 decoding configurations, and random seeds (`[42, 123, 2026]`).
- `src/decoding.py`: Triplet-aware temperature scaling, nucleus (`top-p`) truncation, windowed note-slot repetition penalty, and the 400-note budget safety cutoff.
- `src/metrics.py`: Six descriptive musical features and mean standardized 1D marginal Wasserstein distance ($D$).
- `scripts/01_run_inference.py`: Full inference pipeline generating all 680 AI continuations (`stanford-crfm/music-small-800k`) on POP909.
- `scripts/02_analyze_and_plot.py`: CPU-only deterministic script that regenerates `results/summary_table.csv`, `results/summary_stats.json`, and all vector PDFs in `paper/figures/`.
- `results/reanalysis/`: Reproducible CSV-level statistical reanalysis (`reanalysis.py`, song-cluster bootstrap 95% CIs, paired valid-only contrasts, leave-one-metric-out sensitivity checks, and `REANALYSIS_REPORT.md`) plus targeted GPU event-level diagnostic traces (`diagnostic_traces.json`).
- `paper/`: Final LaTeX manuscript (`main.tex`), bibliography (`references.bib`), compiled PDF (`main.pdf`), and vector figures, and AI_USAGE_REFLECTION.md.
- `skills/`: Three invocable Agent Skills (`results-audit`, `regen-figures`, `citation-claim-check`).

## Quick Reproduction (CPU, < 5 Seconds)
~~~bash
pip install -r requirements.txt
python scripts/02_analyze_and_plot.py
~~~

To rerun the song-cluster bootstrap and sensitivity reanalysis, run `reanalysis.py` from the directory containing `formal_results.csv` (requires `numpy`, `pandas`, and `scipy`):
~~~bash
cd results
python reanalysis/reanalysis.py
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