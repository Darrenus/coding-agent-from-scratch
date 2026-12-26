# Delegate When Full? — Studies 2 and 3

Reproducibility snapshot for the nested-workload and four-question-bundle studies.

[Download the reproducibility package](repro-study2-3.zip).

After extracting it, run:

```bash
python3 repro-study2-3/reproduce.py
```

This offline command requires only Python 3.9 or later and no model calls. It
checks 468 episode records and regenerates Tables 3–5, including the shared A–D
analysis and task/family bootstrap intervals. The package includes the pinned
tasks, generators, three harness patches, final harness source, episode records,
original analysis scripts, and detailed instructions. Experimental data and
patches are preserved from the supplied review package.

Validation completed before release:

- All three patches apply to base commit `5c3b4937488efa92a354ee6863e08e7799ca75f8`.
- The patched harness matches the bundled final source; 30 offline tests pass.
- Study 2 has 216 Flash and 144 V4-Pro records; Study 3 has 108 Flash records.
- Tables 3–5 reproduce from the saved records, with no duplicate or missing cells.
- Predicted sets can be reconstructed and rescored for 462 parsed episodes.
  Five recorded parsing failures are checked for zero scores; one episode has
  truncated error lists and supports aggregate checks only.

Pilot result files and full conversation/tool traces are not included. Their
absence limits verification of pilot measurements and individual-error
provenance. The manuscript is distributed separately. See the archive README
for the exact verification scope and the distinction between item-weighted and
question-macro A–D recall.

Archive SHA-256: `4eef0856e9841153cd8832334800e4542404108bd6fae3415019a4a38b49bb5e`.
