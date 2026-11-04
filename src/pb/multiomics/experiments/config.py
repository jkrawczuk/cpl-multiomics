"""Validated experiment settings without rewriting historical JSON artifacts."""
from copy import deepcopy
from dataclasses import dataclass, field
import math
from numbers import Real
from collections.abc import Mapping

from .estimators import make_estimator


def positive_integer(value, name, *, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def positive_number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def validate_execution(workers, max_outer):
    positive_integer(workers, "workers")
    if max_outer is not None:
        positive_integer(max_outer, "max_outer")


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int
    outer_folds: int
    outer_repeats: int
    inner_folds: int
    C_grid: tuple[float, ...]
    C_vote: float
    qc_pool: str
    _source: dict = field(repr=False, compare=False)

    @classmethod
    def from_mapping(cls, settings):
        if not isinstance(settings, Mapping):
            raise ValueError("Experiment configuration must be an object")
        values = deepcopy(dict(settings))
        required = ("seed", "outer_folds", "inner_folds", "C_grid", "C_vote", "qc_pool")
        missing = [key for key in required if key not in values]
        if missing:
            raise ValueError(f"Missing experiment settings: {', '.join(missing)}")
        seed = values["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        outer = positive_integer(values["outer_folds"], "outer_folds", minimum=2)
        repeats = positive_integer(values.get("outer_repeats", 1), "outer_repeats")
        inner = positive_integer(values["inner_folds"], "inner_folds", minimum=2)
        grid = values["C_grid"]
        if not isinstance(grid, (list, tuple)) or not grid:
            raise ValueError("C_grid must be a nonempty sequence")
        grid = tuple(positive_number(value, "C_grid entry") for value in grid)
        if len(set(grid)) != len(grid) or len({f"{value:g}" for value in grid}) != len(grid):
            raise ValueError("C_grid entries must be distinct, including checkpoint filenames")
        vote = positive_number(values["C_vote"], "C_vote")
        if not isinstance(values["qc_pool"], str) or not values["qc_pool"].strip():
            raise ValueError("qc_pool must be a nonempty path string")
        for name in ("permute_labels", "variance_ranking"):
            if name in values and not isinstance(values[name], bool):
                raise ValueError(f"{name} must be boolean")
        if values.get("permute_labels"):
            permutation_seed = values.get("permutation_seed")
            if isinstance(permutation_seed, bool) or not isinstance(permutation_seed, int) or permutation_seed < 0:
                raise ValueError("Label permutation requires a nonnegative integer permutation_seed")
        if values.get("group_mode") not in (None, "tissue_source_site"):
            raise ValueError("Unsupported group_mode")
        if values.get("group_mode") and repeats != 1:
            raise ValueError("Grouped CV supports one outer repeat")
        if values.get("group_shuffle", False) is not False:
            raise ValueError("Grouped CV uses the fixed unshuffled protocol")
        if "neurons" in values:
            positive_integer(values["neurons"], "neurons")
        # These legacy keys describe a fixed protocol, rather than ignored switches.
        for key, supported in (("neurons", 1), ("backend", "column_generation"),
                               ("class_weight_mode", "balanced"), ("feature_budget", None),
                               ("variance_ranking", False)):
            if key in values and values[key] != supported:
                raise ValueError(f"Unsupported {key}: {values[key]!r}")
        expected_aggregation = ["late_majority", "late_margin", "late_learned"]
        if "aggregation" in values and values["aggregation"] != expected_aggregation:
            raise ValueError("aggregation must match the implemented fixed protocol")
        if "metrics" in values and values["metrics"] != ["balanced_accuracy", "accuracy", "f1", "auroc"]:
            raise ValueError("metrics must match the implemented fixed protocol")
        model = make_estimator(values.get("estimator"))
        if "class_weight_mode" in values and hasattr(model, "class_weight_mode"):
            if model.class_weight_mode != values["class_weight_mode"]:
                raise ValueError("Conflicting estimator and protocol class weights")
        return cls(seed, outer, repeats, inner, grid, vote, values["qc_pool"], values)

    def to_dict(self):
        """Keep original optional keys and number representation for provenance."""
        return deepcopy(self._source)

    def validate_dataset(self, dataset):
        import numpy as np
        if set(np.unique(dataset.labels)) != {0, 1}:
            raise ValueError("Experiment labels must be binary 0/1")
        views = self._source.get("views")
        if views is not None and views != [*dataset.modalities, "early_all"]:
            raise ValueError("Configured views do not match dataset modalities")
        if any(len(dataset.feature_indices[name]) == 0 for name in dataset.modalities):
            raise ValueError("Each modality needs an eligible feature pool")
