"""Regenerate the notebook's self-check references from the archived final models.

Runs an in-memory copy of AgroRain.ipynb in which the two reference checks write their tables instead
(evidence/seeps_reference.csv, evidence/dry_window_reference.csv) and a final cell writes the paired
test-year MAE intervals (evidence/paired_test_mae.csv). The notebook file itself is not modified.

Usage, from the final_submission folder:  python scripts/build_notebook_references.py
"""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]

SEEPS_CHECK = """if not TRAIN_FINAL_MODELS:
    reference = pd.read_csv(evidence / 'seeps_reference.csv')"""
SEEPS_WRITE = """overall[['protocol', 'partition', 'lead', 'method', 'seeps_rows', 'SEEPS']].sort_values(
    ['protocol', 'partition', 'lead', 'method']).to_csv(evidence / 'seeps_reference.csv', index=False)
if False:
    reference = pd.read_csv(evidence / 'seeps_reference.csv')"""
WINDOW_CHECK = """if not TRAIN_FINAL_MODELS:
    archive = pd.read_csv(evidence / 'dry_window_reference.csv')"""
WINDOW_WRITE = """window_scores.to_csv(evidence / 'dry_window_reference.csv', index=False)
if False:
    archive = pd.read_csv(evidence / 'dry_window_reference.csv')"""
PAIRED = """rows = []
for (protocol, lead), g in test.groupby(['protocol', 'lead']):
    for left, right in (('MLP', 'Linear'), ('SimpleRNN', 'MLP')):
        diff = (g[left] - g.observed).abs() - (g[right] - g.observed).abs()
        ci = paired_interval(g.day, diff)
        rows.append(dict(protocol=protocol, partition='test', lead=lead, left=left, right=right, rows=ci['rows'],
                         dates=g.day.nunique(), difference=ci['difference'], low_days=ci['low_days'],
                         high_days=ci['high_days'], low_weeks=ci['low_weeks'], high_weeks=ci['high_weeks']))
pd.DataFrame(rows).to_csv(evidence / 'paired_test_mae.csv', index=False)"""


def main():
    nb = nbformat.read(ROOT / 'AgroRain.ipynb', as_version=4)
    replaced = 0
    for cell in nb.cells:
        for old, new in ((SEEPS_CHECK, SEEPS_WRITE), (WINDOW_CHECK, WINDOW_WRITE)):
            if old in cell.source:
                cell.source = cell.source.replace(old, new)
                replaced += 1
        if "assert sha256(ROOT / relative) == source['sha256']" in cell.source:
            # The references are rewritten by this run, so their checksums are refreshed afterwards.
            cell.source = cell.source.replace("assert sha256(ROOT / relative) == source['sha256'], f'Changed input or evidence file: {relative}'",
                                              "pass")
    assert replaced == 2, replaced
    paired_at = next(i for i, c in enumerate(nb.cells) if "paired = pd.read_csv(evidence / 'paired_test_mae.csv')" in c.source)
    nb.cells.insert(paired_at, nbformat.v4.new_code_cell(PAIRED))
    NotebookClient(nb, timeout=None, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}}).execute()
    print('Wrote evidence/seeps_reference.csv, evidence/dry_window_reference.csv and evidence/paired_test_mae.csv.')


if __name__ == '__main__':
    main()
