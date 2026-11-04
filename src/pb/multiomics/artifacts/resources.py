"""Wall/CPU timing and explicitly process-local resident memory measurements."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time
from uuid import uuid4

from .io import save_json


def process_high_water_rss_bytes():
    """Lifetime peak RSS of this process, excluding children, in bytes.

    getrusage uses bytes on macOS and KiB on Linux. This is not a peak for
    the current phase, nor the memory used by all concurrent workers.
    """
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(value)
    if sys.platform.startswith("linux"):
        return int(value * 1024)
    raise NotImplementedError(f"RSS units are not defined for {sys.platform}")


class ResourceLog:
    """Sample current-process RSS once per second; preserve attempts on resume."""

    def __init__(self, folder, *, resume=False):
        self.folder = Path(folder)
        memory_path = self.folder / "memory.json"
        timing_path = self.folder / "timing.json"
        previous = json.loads(memory_path.read_text()) if resume and memory_path.exists() else {}
        self.rows = json.loads(timing_path.read_text()) if resume and timing_path.exists() else []
        self.samples = list(previous.get("samples", []))
        self.rss_errors = list(previous.get("sampling_errors", []))
        self.prior_peak = max(
            previous.get("process_high_water_rss_bytes", 0),
            max((row.get("process_high_water_rss_bytes", 0) for row in self.rows), default=0),
        )
        self.invocations = list(previous.get("process_invocations", []))
        self.invocation_id = uuid4().hex
        self.process_id = os.getpid()
        self.invocations.append({"invocation_id": self.invocation_id,
                                 "process_id": self.process_id, "platform": sys.platform})
        # Old monotonic timestamps may come from another boot. Never mix them
        # with samples used to calculate a phase peak in this invocation.
        self._invocation_samples = []
        self.phase = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self._closed = False
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.thread.start()

    @property
    def peak_rss_bytes(self):
        """Largest process lifetime peak recorded across attempts, never a sum."""
        return max(self.prior_peak, process_high_water_rss_bytes())

    def monitor(self):
        while not self.stop.is_set():
            try:
                # ps reports RSS in KiB on the supported macOS/Linux platforms.
                output = subprocess.check_output(
                    ["ps", "-o", "rss=", "-p", str(self.process_id)], text=True
                )
                rss = int(output.strip()) * 1024
                with self.lock:
                    sample = {"monotonic": time.perf_counter(), "rss_bytes": rss,
                              "phase": self.phase, "process_id": self.process_id,
                              "invocation_id": self.invocation_id}
                    self.samples.append(sample)
                    self._invocation_samples.append(sample)
            except Exception as error:
                self.rss_errors.append(str(error))
            self.stop.wait(1.)

    @contextmanager
    def measure(self, phase, **tags):
        started = time.perf_counter()
        cpu = time.process_time()
        with self.lock:
            self.phase = phase
        try:
            yield
        finally:
            ended = time.perf_counter()
            with self.lock:
                samples = [sample["rss_bytes"] for sample in self._invocation_samples
                           if started <= sample["monotonic"] <= ended]
                self.phase = None
            row = {"phase": phase, "seconds": ended - started,
                   "cpu_seconds": time.process_time() - cpu,
                   "sampled_peak_rss_bytes": max(samples, default=None),
                   "process_high_water_rss_bytes": process_high_water_rss_bytes(),
                   "process_id": self.process_id, "invocation_id": self.invocation_id,
                   "memory_scope": "current_process_excluding_children", **tags}
            self.rows.append(row)
            save_json(self.folder / "timing.json", self.rows)
            print(json.dumps({"folder": str(self.folder), "step": row}, ensure_ascii=False), flush=True)

    def close(self):
        if self._closed:
            return
        self.stop.set()
        self.thread.join()
        save_json(self.folder / "memory.json", {
            "sampling_seconds": 1., "samples": self.samples,
            "sampling_errors": self.rss_errors,
            "process_high_water_rss_bytes": self.peak_rss_bytes,
            "rss_unit": "bytes", "memory_scope": "individual_process_excluding_children",
            "high_water_scope": "maximum_process_lifetime_peak_across_recorded_attempts",
            "process_invocations": self.invocations,
            "historical_samples_without_invocation_id": any("invocation_id" not in s for s in self.samples),
        })
        self._closed = True
