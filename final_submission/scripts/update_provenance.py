"""Refresh evidence/provenance.json after the temperature + wind revision.

Keeps every original entry whose file still exists (and its recorded sources), drops entries for removed files,
recomputes all checksums, and adds the revision's new data, models, evidence and scripts.

Usage, from the final_submission folder:  python scripts/update_provenance.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from dlnn.revision import sha256  # noqa: E402

REVISION = {'path': 'scripts/build_final_models.py',
            'note': 'temperature + wind revision: five-member final ensembles (2026-12-17)'}
DOWNLOAD = {'path': 'scripts/download_open_meteo_wind.py',
            'note': 'Open-Meteo Previous Runs, ECMWF IFS 0.25, wind_speed_10m leads 0-7 (2026-12-17)'}
TEST_SUMMARY = {'path': 'scripts/wind_seeds/summarise_test.py',
                'note': 'test-year MAE of the input-selection candidates (2026-12-17)'}
NEW_TREES = ['data/open_meteo/forecast_wind', 'data/processed', 'models', 'evidence']
NEW_FILES = ['scripts/download_open_meteo_wind.py', 'scripts/build_final_models.py', 'scripts/update_provenance.py',
             'src/dlnn/weather.py', 'scripts/wind_seeds/summarise_test.py']


def main():
    path = ROOT / 'evidence/provenance.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    files = {}
    for relative, entry in manifest['files'].items():
        if (ROOT / relative).is_file():
            files[relative] = dict(entry, sha256=sha256(ROOT / relative))
    candidates = [p for tree in NEW_TREES for p in (ROOT / tree).rglob('*') if p.is_file()]
    candidates += [ROOT / name for name in NEW_FILES]
    for p in candidates:
        relative = p.relative_to(ROOT).as_posix()
        if p.name == '.DS_Store' or relative == 'evidence/provenance.json' or relative in files:
            continue
        source = (DOWNLOAD if relative.startswith('data/open_meteo/forecast_wind/') else
                  TEST_SUMMARY if relative == 'evidence/input_selection_test.csv' else REVISION)
        files[relative] = {'sha256': sha256(p), 'sources': [source]}
    removed = sorted(set(manifest['files']) - set(files))
    manifest['files'] = dict(sorted(files.items()))
    previous = manifest.get('revision', {}).get('removed_files', 0)
    manifest['revision'] = dict(REVISION, removed_files=previous + len(removed))
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'{len(files)} files checksummed; {len(removed)} removed entries (the single-member rain-only models).')


if __name__ == '__main__':
    main()
