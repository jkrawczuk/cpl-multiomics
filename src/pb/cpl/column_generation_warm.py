"""CPL column generation with an incremental HiGHS model and simplex basis."""
import numpy as np

from .column_generation import ColumnGenerationCPL
from ._highs_warm import _WarmHighsLP


class WarmStartColumnGenerationCPL(ColumnGenerationCPL):
    """Same certified objective as ColumnGenerationCPL, with LP basis reuse.

    The default addition budget is 32. A new solver is created for every fit;
    no native state survives fitting, so clone, pickle and parallel estimators
    remain independent. ``lp_history_`` records LP effort and actual basis reuse.

    Uses SciPy 1.16.3's private bundled HiGHS binding, isolated in _highs_warm.
    ``threads=None`` keeps the native default. Explicit thread settings must be
    compatible with any HiGHS scheduler already initialized in this process.
    """

    def __init__(self, C=1., class_weight_mode='balanced', batch_size=32,
                 pricing_tolerance=1e-8, gap_tolerance=1e-8, max_rounds=1000,
                 time_limit=None, threads=None):
        super().__init__(C=C, class_weight_mode=class_weight_mode, batch_size=batch_size,
                         pricing_tolerance=pricing_tolerance, gap_tolerance=gap_tolerance,
                         max_rounds=max_rounds, time_limit=time_limit)
        self.threads = threads

    def _create_lp_solver(self):
        if self.threads is not None and (
            isinstance(self.threads, (bool, np.bool_))
            or not isinstance(self.threads, (int, np.integer)) or self.threads < 1
        ):
            raise ValueError('threads must be a positive integer or None')
        self.lp_history_ = []
        return _WarmHighsLP(self.lp_history_, threads=self.threads)
