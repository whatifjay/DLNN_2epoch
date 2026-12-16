"""The restart guard must check live sources, including newly added source files."""
import importlib.util
import io
import json
import subprocess
import sys

import pytest

from dlnn.paths import ROOT
from dlnn.revision import sha256

spec = importlib.util.spec_from_file_location('run_final', ROOT / 'scripts/run_final.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

SOURCE_FOLDERS = ('data/raw', 'data/open_meteo', 'data/interim', 'data/external', 'snirh_downloads_v4')


@pytest.fixture
def input_snapshot(tmp_path):
    paths = [tmp_path / folder / 'nested/source.csv' for folder in SOURCE_FOLDERS]
    paths.append(tmp_path / 'stations.csv')
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'original')
    inputs = {path.relative_to(tmp_path).as_posix(): {'size': path.stat().st_size, 'sha256': sha256(path)} for path in paths}
    reports = tmp_path / 'reports'
    reports.mkdir()
    (reports / 'input_hashes.json').write_text(json.dumps(inputs), encoding='utf-8')
    return reports, tmp_path


def test_unchanged_input_snapshot_is_accepted(input_snapshot):
    reports, root = input_snapshot
    runner.verify_inputs(reports, root)


@pytest.mark.parametrize('relative_path', ['data/raw/nested/source.csv', 'stations.csv'])
@pytest.mark.parametrize('mutation', ['changed', 'missing'])
def test_changed_or_missing_input_is_rejected(input_snapshot, relative_path, mutation):
    reports, root = input_snapshot
    source = root / relative_path
    if mutation == 'changed':
        source.write_bytes(b'modified')  # Same length: size alone must not permit reuse.
    else:
        source.unlink()
    with pytest.raises(RuntimeError, match='Original input'):
        runner.verify_inputs(reports, root)


@pytest.mark.parametrize('folder', SOURCE_FOLDERS)
def test_new_source_file_is_rejected(input_snapshot, folder):
    reports, root = input_snapshot
    (root / folder / 'new.csv').write_bytes(b'new')
    with pytest.raises(RuntimeError, match='inventory changed'):
        runner.verify_inputs(reports, root)


def test_recorded_size_is_checked_in_addition_to_hash(input_snapshot):
    reports, root = input_snapshot
    manifest = reports / 'input_hashes.json'
    inputs = json.loads(manifest.read_text(encoding='utf-8'))
    inputs['stations.csv']['size'] += 1
    manifest.write_text(json.dumps(inputs), encoding='utf-8')
    with pytest.raises(RuntimeError, match='changed or missing: stations.csv'):
        runner.verify_inputs(reports, root)


def test_recorded_runtime_environment_is_checked(tmp_path):
    import importlib.metadata
    import platform
    expected = dict(python=platform.python_version(), platform=platform.system(), machine=platform.machine(),
                    versions={'numpy': importlib.metadata.version('numpy')})
    path = tmp_path / 'environment.json'
    path.write_text(json.dumps(expected), encoding='utf-8')
    runner.verify_environment(tmp_path)
    expected['versions']['numpy'] = 'incompatible-version'
    path.write_text(json.dumps(expected), encoding='utf-8')
    with pytest.raises(RuntimeError, match='environment changed'):
        runner.verify_environment(tmp_path)


def test_tee_shutdown_preserves_borrowed_streams():
    console, log = io.StringIO(), io.StringIO()
    stream = runner.Tee(console, log)
    assert stream.write('saved output\n') == 13
    stream.close()
    assert console.getvalue() == log.getvalue() == 'saved output\n'
    assert not console.closed and not log.closed
    log.close()  # the runner owns its log and closes it before logging.shutdown()
    stream.close()
    stream.flush()
    assert not console.closed


def test_absl_shutdown_after_redirected_runner_log(tmp_path):
    code = '''
import sys
from contextlib import redirect_stderr
from pathlib import Path
from scripts.run_final import Tee
with Path(sys.argv[1]).open('w', encoding='utf-8') as log:
    with redirect_stderr(Tee(sys.stderr, log)):
        from absl import logging
        logging.warning('shutdown regression check')
print('finished')
'''
    path = tmp_path / 'shutdown.log'
    result = subprocess.run([sys.executable, '-c', code, str(path)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'finished' in result.stdout and 'shutdown regression check' in path.read_text()
    assert 'Exception ignored' not in result.stderr and 'AttributeError' not in result.stderr


@pytest.fixture
def accepted_delivery(tmp_path, monkeypatch):
    config = json.loads((ROOT / 'configs/agro_rain_final.json').read_text(encoding='utf-8'))
    reports = tmp_path / 'reports'
    out = reports / 'proof_of_concept'
    out.mkdir(parents=True)
    for i in range(1, 6):
        (reports / f'S{i:02}_verified.json').write_text('{}')
    for stage in ('S06', 'S07'):
        marker = out / f'{stage}_proof_of_concept.json'
        marker.write_text('{}')
        notebook = tmp_path / f'{stage}.ipynb'
        notebook.write_text(json.dumps({'cells': [dict(cell_type='code', execution_count=1, outputs=[])]}))
        presentation = out / f'{stage}_notebooks.json'
        presentation.write_text(json.dumps(dict(computational_checkpoint=sha256(marker),
                                               notebooks={notebook.name: sha256(notebook)})))
        (out / f'{stage}_ACCEPTANCE.json').write_text(json.dumps(dict(
            status='accepted_provisional', full_scientific_acceptance=False,
            computational_checkpoint_sha256=sha256(marker), notebook_marker_sha256=sha256(presentation))))
    called = []
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'revision_paths', lambda run_id: (reports, tmp_path / 'processed'))
    monkeypatch.setattr(runner, 'verify_environment', lambda path: None)
    monkeypatch.setattr(runner, 'verify_inputs', lambda path: None)
    monkeypatch.setattr(runner, 'run_stage', lambda stage, config: called.append(stage))
    return config, out, called


def test_verification_only_requires_all_checkpoints_before_any_stage(accepted_delivery):
    config, out, called = accepted_delivery
    (out / 'S07_proof_of_concept.json').unlink()
    with pytest.raises(RuntimeError, match='cannot compute missing work'):
        runner.verify_only(config)
    assert called == []


@pytest.mark.parametrize('changed', ['S06_ACCEPTANCE.json', 'S07_proof_of_concept.json', 'S07_notebooks.json'])
def test_verification_only_rejects_stale_acceptance_before_any_stage(accepted_delivery, changed):
    config, out, called = accepted_delivery
    path = out / changed
    value = json.loads(path.read_text())
    if changed.endswith('ACCEPTANCE.json'):
        value['full_scientific_acceptance'] = True
    else:
        value['changed'] = True
    path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match='acceptance no longer matches'):
        runner.verify_only(config)
    assert called == []


def test_verification_only_rejects_changed_executed_notebook(accepted_delivery):
    config, out, called = accepted_delivery
    (out.parent.parent / 'S06.ipynb').write_text('{}')
    with pytest.raises(RuntimeError, match='notebook changed'):
        runner.verify_only(config)
    assert called == []


def test_verification_only_preserves_every_saved_file(accepted_delivery):
    config, out, called = accepted_delivery
    root = out.parent.parent
    before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
    result = runner.verify_only(config)
    assert result['status'] == 'verified_provisional' and result['full_scientific_acceptance'] is False
    assert called == [f'S{i:02}' for i in range(1, 8)]
    assert result['executed_notebook_code_cells'] == {'S06.ipynb': 1, 'S07.ipynb': 1}
    assert before == {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
