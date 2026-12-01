---
name: results-audit
description: Audit numerical consistency between experimental summary statistics (results/summary_stats.json) and LaTeX Table 1 in paper/main.tex.
---
# Results Audit Skill

Run from the repository root to verify every number in Table 1 against computed experimental outputs:
~~~bash
python skills/results-audit/scripts/audit_results.py --stats results/summary_stats.json --tex paper/main.tex
~~~
