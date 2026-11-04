"""Synthetic single-CPL integration check; not biological evidence."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pb.cpl import ColumnGenerationCPL
from pb.multiomics.artifacts.io import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/smoke.json"))
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    y = np.tile([0, 1], 60)
    X = rng.normal(size=(len(y), 30))
    X[:, :9] += (2*y[:, None]-1)*.8
    train, test = train_test_split(np.arange(len(y)), test_size=.25, stratify=y, random_state=42)
    model = make_pipeline(StandardScaler(), ColumnGenerationCPL(C=8))
    model.fit(X[train], y[train])
    score = model.decision_function(X[test])
    pred = model.predict(X[test])
    clf = model[-1]
    save_json(args.output, {"purpose": "synthetic software check, no biological conclusions",
        "classifier": "pb.cpl.ColumnGenerationCPL", "models": 1,
        "balanced_accuracy": float(balanced_accuracy_score(y[test], pred)),
        "certified": clf.certified_, "certificate": clf.certificate_,
        "train_ids": train.tolist(), "test_ids": test.tolist(), "score": score.tolist(),
        "y_true": y[test].tolist(), "y_pred": pred.tolist()})
    print(f"Synthetic smoke passed: one certified CPL; output: {args.output}")


if __name__ == "__main__":
    main()
