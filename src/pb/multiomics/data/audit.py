"""Bounded, reproducible TCGA-LGG source audit; no model fitting or full matrices."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
from urllib.request import Request, urlopen
import zlib

BASE_URL = "https://tcga.xenahubs.net/download/TCGA.LGG.sampleMap/"
DATASETS = {
    "mrna": "HiSeqV2",
    "methylation": "HumanMethylation450",
    "mirna": "miRNA_HiSeq_gene",
}
CLINICAL = "LGG_clinicalMatrix"
GRADE_FIELD = "neoplasm_histologic_grade"
GRADE_MAP = {"G2": 0, "G3": 1}
SAMPLE_PATTERN = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-(\d{2})(?:[A-Z0-9-]*)$")
PREFIX_LIMIT = 131072
SMALL_FILE_LIMIT = 2 * 1024 * 1024


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def fetch(url, limit, *, complete):
    """Read a bounded prefix; require proven EOF/total length for complete files."""
    request = Request(url, headers={"Range": f"bytes=0-{limit - 1}",
                                   "User-Agent": "cpl-multiomics-source-audit/0.1"})
    with urlopen(request, timeout=30) as response:
        raw = response.read(limit + 1 if complete else limit)
        content_range = response.headers.get("Content-Range")
        length = response.headers.get("Content-Length")
        total = None
        if response.status == 206 and not content_range:
            raise ValueError(f"Partial response without Content-Range: {url}")
        if content_range:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
            if match is None or int(match[1]) != 0:
                raise ValueError(f"Unexpected Content-Range for {url}: {content_range}")
            total = int(match[3])
        elif response.status == 200 and length:
            total = int(length)
        if complete and (len(raw) > limit or (total is not None and len(raw) != total)):
            raise ValueError(f"Complete-file limit exceeded or truncated response: {url}")
        if not raw:
            raise ValueError(f"Empty response: {url}")
        metadata = {
            "url": url, "resolved_url": response.geturl(),
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "http_status": response.status, "content_range": content_range,
            "remote_total_bytes": total, "etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified"),
            "bytes_saved": len(raw), "sha256": sha256(raw),
            "scope": "complete" if complete else "compressed_prefix_only",
        }
    return raw, metadata


def download_sources(directory):
    directory.mkdir(parents=True, exist_ok=False)
    tasks = []
    for modality, name in DATASETS.items():
        tasks.extend([(f"{modality}.metadata.json", BASE_URL + name + ".json", True),
                      (f"{modality}.tsv.gz.prefix", BASE_URL + name + ".gz", False)])
    tasks.extend([("clinical.metadata.json", BASE_URL + CLINICAL + ".json", True),
                  ("clinical.tsv", BASE_URL + CLINICAL, True)])

    def download(task):
        name, url, complete = task
        raw, record = fetch(url, SMALL_FILE_LIMIT if complete else PREFIX_LIMIT, complete=complete)
        (directory / name).write_bytes(raw)
        return {"path": name, **record}

    with ThreadPoolExecutor(max_workers=4) as pool:
        entries = list(pool.map(download, tasks))
    manifest = {"schema_version": 1, "source": "UCSC Xena TCGA legacy hub",
                "files": entries,
                "limits": {"matrix_prefix_bytes": PREFIX_LIMIT,
                           "complete_small_file_bytes": SMALL_FILE_LIMIT},
                "note": "SHA-256 hashes describe saved bytes, not full omics matrices. "
                        "Remote ETags are version hints, not assumed cryptographic checksums."}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def verify_sources(directory):
    directory = directory.resolve()
    manifest = json.loads((directory / "manifest.json").read_text())
    for record in manifest["files"]:
        path = (directory / record["path"]).resolve()
        if not path.is_relative_to(directory) or Path(record["path"]).is_absolute():
            raise ValueError("Invalid manifest path")
        raw = path.read_bytes()
        if len(raw) != record["bytes_saved"] or sha256(raw) != record["sha256"]:
            raise ValueError(f"Cached source integrity check failed: {record['path']}")
    return manifest


def parse_matrix_prefix(raw):
    """Keep only complete lines from a deliberately truncated gzip stream."""
    decoded = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw, 8 * 1024 * 1024)
    if b"\n" not in decoded:
        raise ValueError("Matrix prefix does not include a complete header")
    lines = decoded[:decoded.rfind(b"\n")].decode("utf-8").splitlines()
    rows = list(csv.reader(lines, delimiter="\t"))
    header, features = rows[0], rows[1:]
    if len(header) < 2:
        raise ValueError("Matrix requires sample columns")
    samples = header[1:]
    missing = 0
    nonfinite = 0
    numeric = 0
    minimum = None
    maximum = None
    for row in features:
        if len(row) != len(header):
            raise ValueError("Malformed complete matrix row")
        for value in row[1:]:
            if value.lower() in {"", "na", "nan", "null", "n/a"}:
                missing += 1
                continue
            number = float(value)
            if not math.isfinite(number):
                nonfinite += 1
                continue
            numeric += 1
            minimum = number if minimum is None else min(minimum, number)
            maximum = number if maximum is None else max(maximum, number)
    return samples, {
        "scope": "complete header; leading complete feature rows only",
        "feature_rows_inspected": len(features),
        "duplicate_feature_ids_in_prefix": sum(v - 1 for v in Counter(r[0] for r in features).values()),
        "cells_inspected": len(features) * len(samples),
        "missing_cells_in_prefix": missing, "nonfinite_cells_in_prefix": nonfinite,
        "numeric_cells_in_prefix": numeric,
        "numeric_min_in_prefix": minimum, "numeric_max_in_prefix": maximum,
        "total_feature_count": None, "global_missingness": None,
        "full_matrix_validated": False,
    }


def index_samples(samples):
    primary = defaultdict(list)
    all_patients = Counter()
    invalid = 0
    sample_types = Counter()
    for sample in samples:
        match = SAMPLE_PATTERN.fullmatch(sample)
        if match is None:
            invalid += 1
            continue
        patient, sample_type = match.groups()
        all_patients[patient] += 1
        sample_types[sample_type] += 1
        if sample_type == "01":
            primary[patient].append(sample)
    unique = {patient: values[0] for patient, values in primary.items() if len(values) == 1}
    summary = {
        "sample_columns": len(samples), "unique_sample_ids": len(set(samples)),
        "duplicate_sample_columns": len(samples) - len(set(samples)),
        "invalid_tcga_sample_ids": invalid, "sample_type_counts": dict(sorted(sample_types.items())),
        "unique_patients_all_sample_types": len(all_patients),
        "patients_with_multiple_columns_all_sample_types": sum(v > 1 for v in all_patients.values()),
        "primary_tumor_patients": len(primary), "unambiguous_primary_patients": len(unique),
        "ambiguous_primary_patients_excluded": sum(len(v) != 1 for v in primary.values()),
    }
    return unique, summary


def parse_clinical(text):
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    required = {"sampleID", "_PATIENT", GRADE_FIELD}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("Required clinical columns are absent")
    by_patient = defaultdict(set)
    grades = Counter()
    seen = Counter()
    rows = 0
    invalid = 0
    nonprimary = 0
    for row in reader:
        if None in row or any(row[field] is None for field in required):
            raise ValueError("Malformed clinical row")
        rows += 1
        sample = row["sampleID"]
        seen[sample] += 1
        match = SAMPLE_PATTERN.fullmatch(sample)
        if match is None or row["_PATIENT"] != match[1]:
            invalid += 1
            continue
        if match[2] != "01":
            nonprimary += 1
            continue
        grade = row[GRADE_FIELD].strip()
        grades[grade or "<empty>"] += 1
        by_patient[match[1]].add(grade)
    labels = {patient: next(iter(values)) for patient, values in by_patient.items()
              if len(values) == 1 and next(iter(values)) in GRADE_MAP}
    summary = {
        "rows": rows, "duplicate_sample_rows": sum(v - 1 for v in seen.values()),
        "invalid_or_mismatched_patient_ids": invalid, "nonprimary_rows": nonprimary,
        "grade_field": GRADE_FIELD, "grade_counts_primary_rows": dict(sorted(grades.items())),
        "primary_patients": len(by_patient), "eligible_grade_patients": len(labels),
        "conflicting_grade_patients_excluded": sum(len(v) > 1 for v in by_patient.values()),
        "ineligible_or_missing_grade_patients": sum(len(v) == 1 and next(iter(v)) not in GRADE_MAP
                                                    for v in by_patient.values()),
    }
    return labels, summary


def build_cohort(indices, labels):
    common = set.intersection(*(set(index) for index in indices.values()))
    eligible = sorted(common.intersection(labels))
    records = [{"patient_id": patient, "grade": labels[patient],
                "label": GRADE_MAP[labels[patient]],
                **{f"{modality}_sample": index[patient] for modality, index in indices.items()}}
               for patient in eligible]
    counts = Counter(row["grade"] for row in records)
    return records, {
        "matched_primary_patients_before_grade": len(common),
        "excluded_missing_or_ineligible_clinical_grade": len(common) - len(eligible),
        "eligible_patients": len(eligible), "grade_counts": dict(sorted(counts.items())),
        "eligible_clinical_patients_without_all_omics": len(set(labels) - common),
        "label_mapping": GRADE_MAP,
        "sample_policy": "type 01 only; exclude patients with more than one primary column "
                         "in any required omics; clinical grades must agree across primary rows",
        "selection_uses_expression_values": False,
    }


def audit(directory):
    manifest = verify_sources(directory)
    indices, modalities = {}, {}
    remote_files = {entry["path"]: entry for entry in manifest["files"]}
    for modality in DATASETS:
        metadata = json.loads((directory / f"{modality}.metadata.json").read_text())
        samples, prefix_summary = parse_matrix_prefix((directory / f"{modality}.tsv.gz.prefix").read_bytes())
        indices[modality], sample_summary = index_samples(samples)
        modalities[modality] = {
            **sample_summary, **prefix_summary,
            "source_version": metadata.get("version"), "unit": metadata.get("unit"),
            "platform": metadata.get("PLATFORM"), "security": metadata.get("security"),
            "redistribution": metadata.get("redistribution"),
            "wrangling_procedure": metadata.get("wrangling_procedure"),
            "remote_compressed_bytes": remote_files[f"{modality}.tsv.gz.prefix"]["remote_total_bytes"],
        }
    labels, clinical = parse_clinical((directory / "clinical.tsv").read_text())
    cohort, cohort_summary = build_cohort(indices, labels)
    if not cohort or len(cohort_summary["grade_counts"]) != 2:
        raise ValueError("No usable binary matched cohort")
    summary = {
        "schema_version": 1, "dataset": "TCGA-LGG legacy Xena",
        "clinical_version": json.loads((directory / "clinical.metadata.json").read_text()).get("version"),
        "source_manifest_sha256": sha256((directory / "manifest.json").read_bytes()),
        "downloaded_bytes": sum(entry["bytes_saved"] for entry in manifest["files"]),
        "modalities": modalities, "clinical": clinical, "cohort": cohort_summary,
        "limitations": [
            "Omics matrices inspected only as bounded compressed prefixes; no full data validation.",
            "Feature counts, global missingness, global duplicate feature IDs and batch structure remain unaudited.",
            "Level-3 inputs already contain upstream processing; evaluation would be conditional on those inputs.",
            "Sample barcode mapping is checked, but aliquot-level identity and upstream replicate handling are not.",
            "This cohort is not asserted to reproduce the MOGONET cohort.",
            "No classifier trained and no experimental hyperparameters selected.",
        ],
    }
    return cohort, summary


def write_outputs(directory, cohort, summary):
    output = directory / "audit.json"
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    with (directory / "cohort.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cohort[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(cohort)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True,
                        help="New directory for download, existing directory with --offline")
    parser.add_argument("--offline", action="store_true", help="Verify cache and repeat audit without network")
    args = parser.parse_args()
    directory = args.raw_dir.resolve()
    if not args.offline:
        download_sources(directory)
    cohort, summary = audit(directory)
    write_outputs(directory, cohort, summary)
    print(json.dumps({"audit": str(directory / "audit.json"),
                      "downloaded_bytes": summary["downloaded_bytes"],
                      "cohort": summary["cohort"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
