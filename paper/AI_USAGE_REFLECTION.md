# AI Usage Reflection

## 1. Overview of AI-Assisted Workflow
Throughout this mini-thesis project (*When Does Sampling Break Musicality? An Empirical Recipe for Decoding Strategies in Symbolic MIDI Generation*), I collaborated with an LLM assistant (Gemini) across five stages: research scoping, experimental engineering, failure diagnosis, manuscript drafting, and reproducibility packaging. Rather than asking AI to generate a one-shot report, I structured the workflow as an iterative human-in-the-loop loop where AI accelerated implementation while human domain judgment controlled scope, debugging, auditory verification, and final claims.

## 2. Where AI Genuinely Helped and Sped Up the Work
1. **Rapid Topic Scoping and Feasibility Filtering:**
   Early on, I explored extending a hardware-oriented physiological sensing prototype (HW2) and 3D Gaussian Splatting (3DGS). AI helped evaluate compute bottlenecks against the 19-day deadline and lack of a local high-end GPU, steering the project toward symbolic MIDI generation—a domain where pretrained models run fast on a single cloud T4 GPU and objective musicality metrics run in seconds on CPU.
2. **Code Introspection and Triplet-Aware Decoding Implementation:**
   To test decoding parameters beyond what the `anticipation` library exposes by default, AI inspected the internal source code of `anticipation.sample.add_token`. Identifying that each musical event is predicted as a 3-token tuple `(time, duration, note)` allowed us to write a clean context-manager patch that applies temperature scaling and nucleus (`top-p`) truncation properly, while restricting repetition penalty strictly to the note slot (`i=2`) so timing advancement logits (`i=0`) were not corrupted.
3. **Fault-Tolerant Batch Experimentation and Visualization:**
   AI generated modular Python scripts with fixed random seeds (`42`, `123`, `2026`), per-song Google Drive checkpointing, and automated matplotlib PDF figure generation (`fig1_pianoroll_cases.pdf`, `fig2_temp_guardrail.pdf`, `fig3_rep_penalty_cliff.pdf`). This compressed end-to-end engineering—from smoke test to 680 completed continuations—into a single day.
4. **Automated Quality Assurance via Agent Skills:**
   To prevent manual transcription errors and satisfy reproducibility standards, I used AI to scaffold three standalone Python Agent Skills (`results-audit`, `regen-figures`, and `citation-claim-check`) that programmatically verify every cell of LaTeX Table 1 against `results/summary_stats.json` and validate all BibTeX keys and figure paths.

## 3. Where AI Fell Short and Required Human Intervention
1. **Unanticipated Infinite-Loop Collapse in Pilot Code:**
   During the initial 5-song pilot run, the AI-generated repetition-penalty patch triggered an unexpected failure on POP909 piece `413` (`T=0.6, rp=1.2`): the model repeatedly emitted notes without advancing musical time, stalling execution for over 21 minutes and exhausting 13.8/15.0 GB of GPU memory. I had to manually abort the process, diagnose the non-advancing loop, and redesign the decoder with FP16 inference, `use_cache=False`, and a hard `max_notes=400` safety cutoff. Crucially, this human debugging step turned an engineering bug into one of the paper's core metrics (**Time-Freeze Collapse Rate**).
2. **Blindness to Metric Artifacts Without Domain Interpretation:**
   In the full 680-sample summary table, `T=1.5, top_p=1.00` achieved the highest Groove Consistency (`0.637`), which a naive automated summary would misinterpret as superior rhythmic quality. Inspecting the accompanying Note Density drop (`3.49 notes/s` vs. `5.25 notes/s` in human music), I identified this as a sparsity artifact where empty time bins inflated Hamming similarity, and explicitly documented this caveat in the paper.
3. **Inability to Judge Musicality Without Human Listening:**
   Objective metrics cannot confirm whether a continuation sounds musically coherent. I rendered representative MIDI outputs to WAV via FluidSynth and personally audited side-by-side continuations (`415.mid`), confirming by ear that `greedy` produced mechanical looping, `rp=1.2` caused immediate chromatic dissonance, and `T=1.2, top_p=0.95` maintained natural harmonic progression.
4. **LaTeX Layout and Preamble Oversights:**
   The initial LaTeX draft produced an overflowing Table 2 that drifted into the References section, and a subsequent package patch initially placed `\usepackage` directives before `\documentclass{article}`, causing compilation errors in Overleaf that I manually resolved and verified.

## 4. Reflection on Time Saved vs. Verification Overhead
Overall, AI reduced boilerplate coding, plotting, and LaTeX formatting time by roughly 60%–70%. However, roughly a third of the saved time had to be reinvested in auditing AI outputs—checking statistical edge cases, listening to generated audio, and enforcing strict numerical consistency between CSV outputs and manuscript tables. AI works best as a high-speed research engineer under tight human verification, not as an autonomous scientist.