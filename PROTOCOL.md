# TCGA-LGG final protocol

This is the numerical protocol supporting the initial Applied Sciences submission.
The historical protocol is preserved at
[experiments/lgg/submitted-protocol.md](experiments/lgg/submitted-protocol.md).

- Cohort: 505 matched primary-tumor patients; 242 grade 2 and 263 grade 3.
- Inputs: 20,222 mRNA, 347,813 methylation, 853 miRNA, 24,776 CNA, and 14,455
  recorded-mutation features after fixed cohort QC. Total: 408,119.
- Comparisons: full QC pool, top-min(2000,p) population variance, and
  top-min(2000,p) ANOVA F, separately in each omics block.
- Rankings are computed before scaling on each training partition. Source
  indices break ranking ties. The same training-local selection and scaler
  can be reused across C values within that partition.
- Scaling: training mean and standard deviation; scale 1 for constant features.
- Outer CV: 5 stratified folds, repeated with seeds 20261101, 20261102, 20261103.
- Inner CV: 3 stratified folds; seed 20261201 + 100*repeat + outer_fold.
- C grid: 4, 8, 16, 24. Choose mean inner accuracy independently per view.
  Ties within 1e-12 select the smaller C. Refit on the full outer training set.
- Solver: WarmStartColumnGenerationCPL, balanced class weights, batch size 32,
  pricing/gap tolerances 1e-8, max 1000 rounds, 1800 seconds per fit, one HiGHS thread.
- Views: five individual omics and their feature concatenation.
- Late integration: majority of five decisions, mean score divided by each
  model's coefficient L1 norm, and mean score divided by its coefficient L2 norm.
  A zero norm contributes zero. Fixed decision threshold: score >= 0.
- Measures: accuracy, binary F1 for G3, and AUROC from scores. Majority AUROC
  uses vote fraction. Report mean and sample SD over 15 outer folds.
- Agreement analysis: 5:0, 4:1, 3:2; record counts and correctness, also by
  predicted grade. Each patient contributes one outer-test prediction per repeat.
- Expected fits: 3240 inner fits and 270 outer refits, 3510 total.
- Training uses two worker processes with numerical-library thread limits of one.

Preparation and output directories are controlled by the documented Makefile
targets and optional `CPL_DATASET`/`CPL_RESULTS` environment variables. Run
snapshots, configuration, splits, timing, model coefficients, and independent
certificates are stored locally. Published aggregates are kept separately.
