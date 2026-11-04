"""Download immutable Xena inputs and materialize aligned, unfiltered matrices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

import numpy as np

from .audit import DATASETS, verify_sources
from ..artifacts.io import file_hash


def download_full(audit_dir, raw_dir):
    manifest = verify_sources(audit_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    previous = {entry["path"]: entry for entry in manifest["files"]}

    def download(modality):
        prefix = previous[f"{modality}.tsv.gz.prefix"]
        expected = prefix["remote_total_bytes"]
        path = raw_dir / f"{modality}.tsv.gz"
        sidecar = raw_dir / f"{modality}.download.json"
        if path.exists() and sidecar.exists():
            record = json.loads(sidecar.read_text())
            if path.stat().st_size != expected or file_hash(path) != record["sha256"]:
                raise ValueError(f"Existing raw file failed verification: {path}")
            return record
        if path.exists():
            raise FileExistsError(f"Raw file without manifest: {path}")
        temporary = path.with_suffix(".gz.part")
        digest = hashlib.sha256()
        request = Request(prefix["url"], headers={"Range": f"bytes=0-{expected - 1}",
                                                  "User-Agent": "cpl-multiomics/0.1"})
        started = time.perf_counter()
        with urlopen(request, timeout=60) as response, temporary.open("wb") as target:
            if prefix.get("etag") and response.headers.get("ETag") != prefix["etag"]:
                raise ValueError(f"Remote version changed since bounded audit: {modality}")
            count = 0
            prefix_bytes = b""
            last_progress = 0
            while block := response.read(1024 * 1024):
                count += len(block)
                if count > expected:
                    raise ValueError("Remote file exceeded recorded size")
                if len(prefix_bytes) < prefix["bytes_saved"]:
                    prefix_bytes += block[:prefix["bytes_saved"] - len(prefix_bytes)]
                digest.update(block)
                target.write(block)
                if count - last_progress >= 32 * 1024 * 1024:
                    print(f"download {modality}: {count}/{expected} bytes", flush=True)
                    last_progress = count
            if count != expected:
                raise ValueError(f"Truncated full download: {modality} ({count}/{expected})")
            if hashlib.sha256(prefix_bytes).hexdigest() != prefix["sha256"]:
                raise ValueError(f"Full download prefix differs from audited input: {modality}")
            record = {"modality": modality, "url": prefix["url"],
                      "resolved_url": response.geturl(), "bytes": count,
                      "sha256": digest.hexdigest(), "etag": response.headers.get("ETag"),
                      "last_modified": response.headers.get("Last-Modified"),
                      "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                      "seconds": time.perf_counter() - started,
                      "prefix_matches_bounded_audit": True}
        os.replace(temporary, path)
        sidecar.write_text(json.dumps(record, indent=2) + "\n")
        print(f"download complete: {modality}, {count} bytes", flush=True)
        return record

    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(download, DATASETS))
    (raw_dir / "manifest.json").write_text(json.dumps({"files": records}, indent=2) + "\n")


def materialize(audit_dir, raw_dir, processed_dir):
    verify_sources(audit_dir)
    existing_manifest=processed_dir/"manifest.json"
    if existing_manifest.exists():
        summary=json.loads(existing_manifest.read_text())
        if file_hash(audit_dir/"cohort.tsv")!=summary["cohort_file_sha256"]:
            raise ValueError("Existing processed data use a different cohort")
        for modality,record in summary["modalities"].items():
            if file_hash(processed_dir/f"{modality}.npy")!=record["matrix_sha256"]:
                raise ValueError("Existing processed matrix failed verification")
            if file_hash(raw_dir/f"{modality}.tsv.gz")!=record["raw_sha256"]:
                raise ValueError("Existing raw matrix failed verification")
        for name,key in [("labels.npy","labels_sha256"),("patient_ids.json","patient_ids_sha256")]:
            if file_hash(processed_dir/name)!=summary[key]:
                raise ValueError("Existing cohort labels/IDs failed verification")
        print("Existing processed data verified; no files overwritten.",flush=True)
        return summary
    with (audit_dir / "cohort.tsv").open() as stream:
        cohort = list(csv.DictReader(stream, delimiter="\t"))
    if len({row["patient_id"] for row in cohort}) != len(cohort):
        raise ValueError("Cohort patient IDs are not unique")
    processed_dir.mkdir(parents=True, exist_ok=True)
    labels = np.array([int(row["label"]) for row in cohort], dtype=np.int8)
    np.save(processed_dir / "labels.npy", labels)
    (processed_dir / "patient_ids.json").write_text(json.dumps([r["patient_id"] for r in cohort]))
    summaries = {}
    for modality in DATASETS:
        path = raw_dir / f"{modality}.tsv.gz"
        record = json.loads((raw_dir / f"{modality}.download.json").read_text())
        if file_hash(path) != record["sha256"]:
            raise ValueError(f"Raw integrity check failed: {modality}")
        destination = processed_dir / f"{modality}.npy"
        if destination.exists():
            raise FileExistsError(f"Do not overwrite existing processed matrix: {destination}")
        started = time.perf_counter()
        with gzip.open(path, "rb") as stream:
            header = stream.readline().decode().rstrip("\r\n").split("\t")[1:]
            n_features = sum(1 for line in stream if line.strip())
        if len(set(header)) != len(header):
            raise ValueError("Repeated source sample ID")
        sample_to_index = {sample: j for j, sample in enumerate(header)}
        selected = np.array([sample_to_index[row[f"{modality}_sample"]] for row in cohort])
        temporary = processed_dir / f"{modality}.partial.npy"
        matrix = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32,
                                           shape=(n_features, len(cohort)))
        names = []
        missing_source = missing_cohort = nonfinite_source = 0
        all_missing_features = constant_features = 0
        source_min = np.inf
        source_max = -np.inf
        missing_by_patient = np.zeros(len(cohort), dtype=np.int64)
        with gzip.open(path, "rb") as stream:
            stream.readline()
            index = 0
            for line in stream:
                if not line.strip():
                    continue
                name, fields = line.rstrip(b"\r\n").split(b"\t", 1)
                values = np.fromstring(fields.replace(b"NA", b"nan").replace(b"null", b"nan"),
                                       dtype=np.float32, sep="\t")
                if values.size != len(header):
                    raise ValueError(f"Malformed row {index} in {modality}")
                missing_source += int(np.isnan(values).sum())
                nonfinite_source += int(np.isinf(values).sum())
                finite = values[np.isfinite(values)]
                if finite.size:
                    source_min = min(source_min, float(finite.min()))
                    source_max = max(source_max, float(finite.max()))
                aligned = values[selected]
                matrix[index] = aligned
                missing = np.isnan(aligned)
                missing_cohort += int(missing.sum())
                missing_by_patient += missing
                observed = aligned[np.isfinite(aligned)]
                if not observed.size:
                    all_missing_features += 1
                elif observed.max() == observed.min():
                    constant_features += 1
                names.append(name.decode())
                index += 1
                if index % 50000 == 0:
                    print(f"parse {modality}: {index}/{n_features} features", flush=True)
        matrix.flush()
        del matrix
        if index != n_features or len(set(names)) != len(names):
            raise ValueError(f"Feature count mismatch or duplicate IDs: {modality}")
        if nonfinite_source:
            raise ValueError(f"Infinite measurements found: {modality}")
        os.replace(temporary, destination)
        (processed_dir / f"{modality}.features.json").write_text(json.dumps(names))
        summaries[modality] = {
            "features": n_features, "source_sample_columns": len(header),
            "cohort_patients": len(cohort), "raw_sha256": record["sha256"],
            "matrix_sha256": file_hash(destination), "matrix_dtype": "float32",
            "matrix_orientation": "features_by_patients",
            "source_missing_cells": missing_source, "source_cells": n_features * len(header),
            "cohort_missing_cells": missing_cohort, "cohort_cells": n_features * len(cohort),
            "cohort_missing_fraction": missing_cohort / (n_features * len(cohort)),
            "all_missing_features_in_cohort": all_missing_features,
            "constant_observed_features_in_cohort": constant_features,
            "missing_fraction_patient_min": float(missing_by_patient.min() / n_features),
            "missing_fraction_patient_max": float(missing_by_patient.max() / n_features),
            "source_min": source_min, "source_max": source_max,
            "seconds": time.perf_counter() - started,
            "filtering_applied": False,
        }
        print(f"materialized {modality}: {n_features} x {len(cohort)}", flush=True)
    summary = {"cohort_patients": len(cohort),
               "class_counts": {str(i): int((labels == i).sum()) for i in [0, 1]},
               "modalities": summaries,
               "cohort_file_sha256": file_hash(audit_dir / "cohort.tsv"),
               "patient_ids_sha256": file_hash(processed_dir / "patient_ids.json"),
               "labels_sha256": file_hash(processed_dir / "labels.npy"),
               "note": "All source features retained. No global filtering, imputation or scaling. "
                       "Full-cohort quality summaries are descriptive only, not fitted transformations."}
    (processed_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary



def load_dataset(processed_dir=Path('data/processed/lgg-v1'),
                 qc_pool=Path('data/processed/lgg-complete-qc-v1'), *, verify_hashes=True):
    """Expose LGG using the dataset-independent analysis contract."""
    from .dataset import MultiOmicsDataset
    return MultiOmicsDataset.from_directory(processed_dir,qc_pool,verify_hashes=verify_hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "materialize"])
    parser.add_argument("--audit-dir", type=Path, default=Path("data/raw/xena-lgg-audit-2026-10-25"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/xena-lgg-full-2026-10-25"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/lgg-v1"))
    args = parser.parse_args()
    if args.action == "download":
        download_full(args.audit_dir, args.raw_dir)
    else:
        materialize(args.audit_dir, args.raw_dir, args.processed_dir)


if __name__ == "__main__":
    main()
