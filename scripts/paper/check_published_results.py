"""Check frozen aggregate values and submitted assets without biological data."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def rows(name):
    with (ROOT / 'published-results' / name).open() as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check():
    metadata = json.loads((ROOT / 'submission.json').read_text())
    manuscript = ROOT / 'manuscript/mdpi'
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    for name, expected in metadata['aggregate_results_sha256'].items():
        require(digest(ROOT / 'published-results' / name) == expected, f'Changed aggregate: {name}')
    for name, expected in metadata['manuscript_sources_sha256'].items():
        require(digest(manuscript / name) == expected, f'Changed submitted source: {name}')
    require(digest(manuscript / 'main.pdf') == metadata['manuscript_pdf_sha256'], 'Changed submitted PDF')
    fold_rows = rows('outer-fold-metrics.csv')
    require(len(fold_rows) == 405, 'Expected 405 outer-fold rows')
    summary = json.loads((ROOT / 'published-results/summary.json').read_text())
    require(len(summary['groups']) == 27, 'Expected 27 method/input groups')
    checked = 0
    for group in summary['groups']:
        selected = [r for r in fold_rows if r['variant'] == group['variant'] and r['method'] == group['method']]
        require(len(selected) == 15, 'Expected 15 folds per method/input')
        require(len({(r['repeat'], r['fold']) for r in selected}) == 15, 'Duplicate outer fold')
        fields = [f'{side}_{metric}' for side in ('train', 'test') for metric in ('accuracy', 'f1', 'auroc')]
        for field in (*fields, 'input_features', 'active_features'):
            values = np.array([float(r[field]) for r in selected])
            for key, actual in [('mean', values.mean()), ('sd', values.std(ddof=1)),
                                ('min', values.min()), ('max', values.max())]:
                np.testing.assert_allclose(group[field][key], actual, rtol=1e-12, atol=1e-12)
                checked += 1
    agreements = rows('vote-agreement.csv')
    for row in agreements:
        n, correct, incorrect = (int(row[key]) for key in ('n', 'correct', 'incorrect'))
        require(correct + incorrect == n, 'Inconsistent agreement counts')
        if n:
            np.testing.assert_allclose(float(row['correct_fraction']), correct / n)
        np.testing.assert_allclose(float(row['coverage']), n / 505)
    for variant in ('full', 'variance', 'anova'):
        for repeat in range(3):
            selected = [r for r in agreements if r['variant'] == variant and int(r['repeat']) == repeat
                        and r['predicted_group'] == 'all']
            require(len(selected) == 3 and sum(int(r['n']) for r in selected) == 505, 'Agreement coverage mismatch')
    for row in rows('confusions.csv'):
        require(int(row['G2_G2']) + int(row['G2_G3']) == 242, 'G2 coverage mismatch')
        require(int(row['G3_G2']) + int(row['G3_G3']) == 263, 'G3 coverage mismatch')
    result = {'status': 'passed', 'outer_fold_rows': len(fold_rows), 'summary_values_checked': checked,
              'agreement_rows': len(agreements), 'submitted_sources': len(metadata['manuscript_sources_sha256']),
              'submitted_pdf_unchanged': True, 'biological_data_required': False}
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    check()
