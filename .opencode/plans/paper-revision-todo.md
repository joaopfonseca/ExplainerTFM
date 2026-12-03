# Paper revision TODO (expanded benchmark)

Status: written 2026-11-26. The paper lives in `../paper-ijcai/` (outside this repo) and **has not been
touched**. João writes the paper; Claude helps on request (regenerating figures/tables, numbers, checks).

Legend: [ ] open, [x] done. "Repo" items are things Claude can do here; "Paper" items are João's.

## 0. Open decisions
- [ ] Layout: do the new main table + a figure replace both old RF and MLP tables in the main text, or
      does the main text keep one old table and the benchmark goes in as a new section?
- [ ] Wording of the headline claim (see "Facts for the text").
- [ ] `EPFN+raw passthrough` variant: add as an appendix row? (numbers computed, not in any table)

## 0b. Rename the method (decided 2026-11-26: AFTER the cluster passthrough job finishes)
New name (confirmed by João 2026-11-26): **ExplainerTFM**, acronym **ETFM**. Mapping:
`ExplainerPFN` -> `ExplainerTFM`, `explainerpfn` -> `explainertfm`, `EPFN` -> `ETFM`, `epfn` -> `etfm`
(`ExplainerPFNPlotter` -> `ExplainerTFMPlotter`). Do not touch "TabPFN" or "PFN" when it refers to
TabPFN / prior-fitted networks in general.
Do not rsync any rename to the cluster while job 535653 has pending tasks: tasks read the code when
they start, and a renamed package would break `from explainerpfn.datasets import ...`.
Scope, once the name is fixed (everything, including the method name inside results files):
- [ ] Python package `explainerpfn/` and every import (tests, scripts, notebooks, SLURM scripts), class
      `ExplainerPFN`, `ExplainerPFNPlotter`, CLI/doc strings, README, plan files.
- [ ] Checkpoint: verify `final_model.ckp` loads after the package rename (may hold pickled
      `explainerpfn.*` class paths; not verified). Keep a short import alias if it does.
- [ ] Results files: pickle keys (`explainerpfn`, `explainerpfn_statistical+additive`,
      `explainerpfn_additive`, `explainerpfn_time`), the `epfn/` folders, the `EPFN` method labels in
      `expanded_*.csv` and tables, `bootstrap_cis_all_methods.csv` and the other legacy CSVs.
      Rewrite existing pickles/CSVs with a script (225 of 230 prediction pickles are already written),
      mirror on the cluster, and update the `--save-predictions` layout in the SLURM scripts.
- [ ] Table/figure labels ("EPFN"), then the paper (João), `models=epfn=...` CLI labels.
- [ ] Rename the GitHub repo / cluster directory last (SLURM scripts `cd` into `~/ExplainerPFN`).
Rough size today (outside pickles and notebooks): ExplainerPFN 189, explainerpfn 273, EPFN 147,
epfn 112 occurrences; notebooks and ipynb outputs not counted.

## 1. Checkpoint audit (do first, it sets the rerun list)
Existing artifacts are dated 2026-11-02/03; the final weights (`checkpoints/final_model.ckp`, v5) were
settled later. Not verified which checkpoint produced them.
- [ ] Find out the checkpoint behind: synthetic ablation (Fig. 2 / heatmap / line plots), efficiency
      residuals, ACS case study (3 figs), black-box case study (5 figs), DAG recovery (3 figs),
      scalability, synthetic-to-real gap.
- [ ] Rerun on the cluster whatever was not produced with v5. Note: the case-study scripts pin
      `r2_threshold=None` (raw model) on purpose.

## 2. Regenerate / redo
- [ ] Dataset characterization (figure + table): redo on the 45 analysed datasets (currently 11 UCI).
      The claim "dimensionality is the dominant predictor of degradation" rests on it.
- [ ] Synthetic-to-real gap: confirm unaffected by the final model.
- [ ] `base_model_families_*` figures/tables: superseded by the 5-family benchmark; decide what to keep.
      Deep MLP and Naive Bayes exist only for the 11 original datasets; SVM was replaced by k-NN (k=15).
- [x] Cluster: passthrough job 535653 finished (46/46). `predictions_passthrough/` rsynced back,
      `expanded_metrics.py` now reads the `EPFN` row from it (225 pairs, 30 passthrough, flags agree
      with the offline fit; Pearson differs from the offline numbers by at most 2.1e-5).

## 3. New figures / analyses
- [ ] Main figure: Pearson vs feature count (bucket or continuous d) for EPFN, TabPFN-10, RF-10, MLP-10.
- [ ] Per-dataset EPFN vs TabPFN-10 (scatter or paired plot).
- [ ] Passthrough/correction ablation (raw, +corrections, +passthrough, both): numbers exist, no table.
- [ ] Runtime table: EPFN time vs surrogate time incl. SHAP labelling (`time` column of
      `expanded_per_dataset.csv`). Timing experiments were said to come later.
- [ ] Check EPFN's training range for d to explain the d >= 11 weakness (reviewers will ask).
- [ ] Surrogate sample-size curves (n = 2..10) from the by-family appendix tables.

## 4. Paper: main text (João)
- [ ] Datasets paragraph: 46 collected / 45 analysed, three buckets (16/17/13), Thoracic Surgery excluded
      (base-model AUC 0.42-0.50), 70/30 split with test capped at 2,000 rows.
- [ ] Base predictors paragraph: RF, XGBoost, MLP, logistic regression, k-NN (k=15). Resolves
      Seungeun's inline comment asking for more model families.
- [ ] Metrics paragraph: Pearson, Spearman, top-k Jaccard (k = max(1, int(d/3))); 1,000 row-bootstrap
      resamples; dataset-level bootstrap CIs (10,000); paired EPFN-minus-baseline with win rate and
      Wilcoxon p.
- [ ] Few-shot and zero-shot subsections: replace the 11-dataset RF table and the "5 of 11 datasets"
      sentence with the new main table (`expanded_main*.tex`).
- [ ] Method section: describe `r2_threshold=0.9` linear passthrough (default on).
- [ ] Abstract / introduction / conclusion: reword the "competitive" claim to match the data.
- [ ] Limitations: cite the d-bucket numbers for the dimensionality degradation.
- [ ] Hardware paragraph: update if the benchmark ran on the SLURM cluster (corsa).
- [ ] Mention the surrogate protocol: `original`, seed 42, n in {2,4,6,8,10}.

## 5. Paper: appendix (João)
- [ ] Swap the per-dataset RF/MLP tables for `expanded_per_dataset_<family>.tex` (longtables).
- [ ] Dataset details section: use the regenerated `datasets_summary.tex`; explain the dagger (excluded)
      and asterisk (median-imputed) markers, Maj/Min and IR columns.
- [ ] Bootstrap-CI tables: `expanded_*_by_family_with_ci.tex`.
- [ ] Appendix tables use `booktabs`, `makecell`, `longtable`: add `longtable` to `main.tex`.
- [ ] Note that `notebooks/8-analysis-across-datasets.ipynb` writes the legacy `datasets_summary.tex`
      to the same path as the new one; do not rerun it blindly.

## Facts for the text (45 datasets, all families, Pearson / Spearman / Jaccard)
| Method | Pearson | Spearman | Jaccard |
|---|---|---|---|
| EPFN (corrections + passthrough) | 0.697 | 0.659 | 0.546 |
| EPFN no passthrough | 0.683 | 0.633 | 0.533 |
| EPFN raw (no corrections) | 0.626 | 0.601 | 0.497 |
| TabPFN n=10 | 0.698 | 0.712 | 0.640 |
| RF n=10 | 0.643 | 0.648 | 0.570 |
| MLP n=10 | 0.140 | - | - |

- Pearson by bucket, EPFN vs TabPFN-10: d in [3,7) 0.797 vs 0.676; [7,11) 0.704 vs 0.731;
  [11,15) 0.573 vs 0.681. EPFN is behind both baselines at d >= 11.
- Paired (all families), EPFN vs TabPFN-10: Pearson -0.001 (CI -0.085, 0.077); Jaccard -0.094
  (CI -0.142, -0.048). vs RF-10: Pearson +0.054 (CI -0.031, 0.134).
- Corrections add ~0.057 Pearson, the passthrough ~0.014. The baselines get no correction.
- Passthrough fires on 30 of 225 pairs (23 of them logistic regression); threshold 0.9 fixed before
  looking at results; results are flat for thresholds 0.8-0.9, weaker at 0.95.
- EPFN predictions do not reproduce the old stored pickles to 1e-9 (about 7e-3): no exact-equality claim
  against the old 11-dataset numbers.
- Raw EPFN is scale-invariant for Pearson/Spearman/Jaccard; the corrections need only the base model's
  scores and EPFN's own output (no SHAP labels).

## Where things are
- Tables: `notebooks/paper_results/tables/expanded_*.tex`, `datasets_summary.tex`
- CSVs: `notebooks/paper_results/csv/expanded_{per_dataset,summary,paired}.csv`
- Generators: `scripts/results/{expanded_metrics,make_expanded_tables,make_datasets_table}.py`
- Cluster artifacts: `notebooks/paper_results/pickles/{ground_truth,predictions,predictions_passthrough}/`
- Earlier rebuttal commitments (A1 efficiency residuals, B1 black-box case study, B2 extra base-model
  families): `../past-submissions/NeurIPS2026-reviews/rebuttal-experiments.md`
