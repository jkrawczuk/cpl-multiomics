"""Read-only validation before any completed fold is reused."""
import json
from pathlib import Path
import numpy as np

from ..data.dataset import MultiOmicsDataset
from .runner import bind_estimator
from .splits import inner_splits, patient_groups


def load_experiment_dataset(processed, config, *, verify_hashes=False):
    dataset = MultiOmicsDataset.from_directory(processed, config["qc_pool"], verify_hashes=verify_hashes)
    if config.get("permute_labels"):
        labels = np.random.default_rng(config["permutation_seed"]).permutation(dataset.labels)
        dataset = dataset.with_labels(labels, transformation=f"permutation:{config['permutation_seed']}")
    return dataset


def full_partitions(dataset, config, outer, train):
    groups = patient_groups(config, dataset.patient_ids)
    return [{"train": train[a], "valid": train[b]}
            for a, b in inner_splits(train, dataset.labels, config, outer, groups)]


def validate_completed_fold(folder, dataset, config, train, test, partitions, *, selector=None):
    """Validate new signatures and explicit split/label evidence in older folds.

    Historical artifacts are never upgraded or rewritten. Old folders without a
    dataset fingerprint still rely on the input manifest hashes checked by the
    entry point; they cannot acquire a retrospective measurement fingerprint.
    """
    folder = Path(folder)
    required = ["result.json", "split.json", "selection.json", "test_predictions.npz", "fit_records.json"]
    if selector is None:
        required.append("oof.npz")
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise ValueError(f"Incomplete completed fold {folder}: {', '.join(missing)}")
    result = json.loads((folder / "result.json").read_text())
    if not result.get("all_models_certified", result.get("all_CPL_certified", False)):
        raise ValueError(f"Uncertified completed fold: {folder}")
    records = json.loads((folder / "fit_records.json").read_text())
    if not records:
        raise ValueError(f"Missing model records: {folder}")
    for record in records:
        stem = f"{record['stage']}_{record['view']}_C{record['C']:g}"
        if not record.get("certified") or any(not (folder / (stem + suffix)).is_file()
                                             for suffix in (".npz", ".json", ".predictions.npz")):
            raise ValueError(f"Incomplete or uncertified checkpoint: {folder / stem}")
    split = json.loads((folder / "split.json").read_text())
    expected = {"train": list(map(int, train)), "test": list(map(int, test)),
                "inner": [{"train": list(map(int, p["train"])), "valid": list(map(int, p["valid"]))}
                          for p in partitions]}
    if any(split.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Saved fold splits changed: {folder}")
    selection = json.loads((folder / "selection.json").read_text())
    if selector is None and selection.get("C_vote") != config["C_vote"]:
        raise ValueError(f"Voting configuration changed: {folder}")
    with np.load(folder / "test_predictions.npz", allow_pickle=False) as predictions:
        if not np.array_equal(predictions["test"], test) or not np.array_equal(predictions["y"], dataset.labels[test]):
            raise ValueError(f"Saved test patients or labels changed: {folder}")
    if selector is None:
        with np.load(folder / "oof.npz", allow_pickle=False) as predictions:
            if not np.array_equal(predictions["train"], train) or not np.array_equal(predictions["y"], dataset.labels[train]):
                raise ValueError(f"Saved training patients or labels changed: {folder}")
    bind_estimator(folder, config.get("estimator"), selector=selector, C_grid=config["C_grid"],
                   dataset=dataset, train=train, test=test, partitions=partitions)
