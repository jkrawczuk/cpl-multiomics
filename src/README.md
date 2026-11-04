# Python code

The package namespace is `pb`.

```text
pb/
  cpl/           exact LP classifiers and numerical certificates
  multiomics/
    data/        datasets, source checks, and technical QC
    preprocessing/ training-local feature selection and scaling
    experiments/ configuration, splits, fitting, integration, and replay
    analysis/    aggregate and paired summaries
    reporting/   tables and labels
    artifacts/   models, provenance, timing, and memory
```

Classifiers follow the scikit-learn API: `fit`, `predict`, `decision_function`,
`get_params`, `set_params`, `coef_`, `intercept_`, and `classes_`.

- `LinprogCPL`: full LP through SciPy/HiGHS, with dense or sparse storage.
- `ColumnGenerationCPL`: exact LP with column generation and full-input checks.
- `WarmStartColumnGenerationCPL`: column generation with basis reuse between rounds.
- `PrimalCPL`: optional experimental native adapter; not used in the paper.

```python
from pb.cpl import WarmStartColumnGenerationCPL

model = WarmStartColumnGenerationCPL(C=8, batch_size=32)
model.fit(X_train, y_train)
print(model.certificate_)
```

Accepted models must pass numerical feasibility and primal-dual gap checks.
The warm backend uses the private HiGHS interface bundled with pinned SciPy
1.16.3. Dependency upgrades require backend validation. Solver failures are
reported rather than replaced silently by another algorithm.

Feature rankings, scaling, and C selection are restricted to training folds.
Technical cohort QC is a distinct preparation step. Dataset matrices use
feature-by-patient orientation; the estimator API uses sample-by-feature arrays.

Run `make tests` and `make smoke` after code changes. The paper entry points
are documented in the repository README and PROTOCOL.md.
