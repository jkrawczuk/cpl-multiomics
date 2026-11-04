# Frozen submission results

These files are copied byte for byte from the initial five-omics final analysis.
They contain aggregate statistics; individual predictions and identifiers are
not included. Their SHA-256 hashes are recorded in `../submission.json`.

- `outer-fold-metrics.csv`: 405 rows, three inputs x nine methods x 15 outer folds.
- `summary.json`: fold summaries, paired differences, costs, agreement, and checks.
- `vote-agreement.csv`: agreement counts and correctness by repeat and predicted grade.
- `confusions.csv`: aggregate confusion matrices by repeat.
- `C-selection.csv`: chosen C values for each input, view, and outer fold.
- `repeat-metrics.csv`, `paired-fold-differences.csv`, `costs.csv`: supporting summaries.

```sh
make check-results
```

This checks internal numerical consistency and the submitted manuscript assets.
It does not re-fit models. Full saved-model replay after a new run is provided
by `make analyze` and needs the locally prepared data and local model artifacts.
