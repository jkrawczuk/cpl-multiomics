# Working conventions

- This is an independent CPL-only multi-omics research project. Use Poetry.
- Classifier implementations live in `src/pb/cpl/`, with the scikit-learn API.
- Multi-omics code lives in `src/pb/multiomics/`: data, preprocessing, experiments, analysis, reporting and artifacts.
- Keep technical/cohort QC in data and fitted selection/scaling in preprocessing.
- Rank features before scaling, fit only on the current training partition, and preserve stable source-index ties.
- Do not restore the old cpl_multiomics namespace or compatibility modules.
- Do not add vendored modules, complex layers or feature-removal neuron ensembles.
- User-approved experiments use one CPL per view and early/late multi-omics integration.
- Preserve historical artifacts and provenance; record refactors separately.
- Never modify the original complex-layers-paper repository as part of this project.
- Keep preprocessing, feature selection, C selection inside training folds.
- Split by patient and use matched cohorts and identical splits for comparisons.
- Preserve data provenance, raw predictions, scores, feature identities and runtimes.
- Do not commit biological data or patient identifiers. Record data terms separately.
- Synthetic smoke results are software checks, not biological evidence.
- Discuss research results in Polish and match claims to the evidence.
- Run `poetry run python -m unittest discover -s tests -v` and `poetry run cpl-smoke`
  after changes to the core. Source parity checks use CPL_SOURCE_REPO when available.
- Keep working plans, protocols, and research notes in `notes/`.
