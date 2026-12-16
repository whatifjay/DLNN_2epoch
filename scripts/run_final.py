"""Execute approved scientific slices in order; Git delivery stays agent-controlled."""
import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from dlnn.paths import ROOT, revision_paths
from dlnn.revision import run_stage, sha256
from dlnn.training import atomic_json, runner_lock, s06_controls, s06_marker, s06_outputs, stamp


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.console.write(text)
        self.log.write(text)
        self.flush()
        return len(text)

    def flush(self):
        for stream in (self.console, self.log):
            if not stream.closed:
                stream.flush()

    def close(self):
        # Logging can retain this wrapper after the context exits; callers own both streams.
        self.flush()


def verify_environment(reports):
    expected = json.loads((reports / 'environment.json').read_text(encoding='utf-8'))
    if Path(sys.prefix).resolve() != (ROOT / '.venv').resolve():
        raise RuntimeError('Use this repository\'s .venv/Scripts/python.exe to preserve the isolated environment')
    actual = {'python': platform.python_version(), 'platform': platform.system(), 'machine': platform.machine()}
    mismatches = {name: (expected[name], value) for name, value in actual.items() if expected[name] != value}
    for package, version in expected['versions'].items():
        try:
            installed = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        if installed != version:
            mismatches[package] = (version, installed)
    if mismatches:
        raise RuntimeError(f'Recorded environment changed; inspect before cache reuse: {mismatches}')


def execute_point_notebooks(reports, config):
    execute_notebooks(reports, config, 'S06', s06_marker(config),
                      ('05_rain_baselines', '06_rain_mlp', '07_rain_rnn'))


def execute_evaluation_notebooks(reports, config):
    from dlnn.evaluation import stage_marker
    execute_notebooks(reports, config, 'S07', stage_marker(config),
                      ('11_quantile_mlp', '08_dry_window_backtest', '10_robustness'))


def execute_notebooks(reports, config, stage, checkpoint_name, names):
    source_reports = reports
    reports, _ = s06_outputs(config, reports, revision_paths(config['run_id'])[1])
    paths = [ROOT / 'notebooks/revised' / source_reports.name / f'{name}.ipynb'
             for name in names]
    marker = reports / f'{stage}_notebooks.json'
    checkpoint = sha256(reports / checkpoint_name)
    if marker.exists():
        saved = json.loads(marker.read_text(encoding='utf-8'))
        if saved['computational_checkpoint'] == checkpoint and all(
                saved['notebooks'].get(p.relative_to(ROOT).as_posix()) == sha256(p) for p in paths):
            print(f'{stage}: reused executed compatible notebooks', flush=True)
            return
    for path in paths:
        print(f'Executing {path.name} from verified {stage} outputs', flush=True)
        with (reports / f'{stage}_{path.stem}.log').open('a', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-m', 'nbconvert', '--to', 'notebook', '--execute', '--inplace',
                            '--ExecutePreprocessor.timeout=1800', '--ExecutePreprocessor.kernel_name=agro-rain-final',
                            str(path)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        notebook = json.loads(path.read_text(encoding='utf-8'))
        if any(c.get('execution_count') is None or any(o.get('output_type') == 'error' for o in c.get('outputs', []))
               for c in notebook['cells'] if c['cell_type'] == 'code'):
            raise RuntimeError(f'Notebook incomplete: {path.name}')
    atomic_json(marker, dict(computational_checkpoint=checkpoint, profile=s06_controls(config)['profile'], completed_utc=stamp(),
                            notebooks={p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}))


def verify_inputs(reports, root=ROOT):
    """Reject changed inputs and new source files before considering cached stages."""
    inputs = json.loads((reports / 'input_hashes.json').read_text(encoding='utf-8'))
    for folder in ('data/raw', 'data/open_meteo', 'data/interim', 'data/external', 'snirh_downloads_v4'):
        recorded = {path for path in inputs if path.startswith(folder + '/')}
        current = {path.relative_to(root).as_posix() for path in (root / folder).rglob('*') if path.is_file()}
        if current != recorded:
            added, missing = sorted(current - recorded), sorted(recorded - current)
            raise RuntimeError(f'Original input inventory changed in {folder}: added={added}, missing={missing}; '
                               'inspect before resuming')
    for path, expected in inputs.items():
        source = root / path
        if not source.is_file() or source.stat().st_size != expected['size'] or sha256(source) != expected['sha256']:
            raise RuntimeError(f'Original input changed or missing: {path}; inspect before resuming')


def verify_only(config):
    """Require accepted checkpoints before entering any stage's cache-reuse path."""
    from dlnn.evaluation import stage_marker

    if s06_controls(config)['profile'] != 'proof_of_concept':
        raise RuntimeError('Verification-only delivery currently requires the accepted provisional profile')
    reports, processed = revision_paths(config['run_id'])
    out, _ = s06_outputs(config, reports, processed)
    markers = {f'S{i:02}': reports / f'S{i:02}_verified.json' for i in range(1, 6)}
    markers.update(S06=out / s06_marker(config), S07=out / stage_marker(config))
    required = list(markers.values()) + [out / f'{stage}_{suffix}.json'
                for stage in ('S06', 'S07') for suffix in ('ACCEPTANCE', 'notebooks')]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f'Verification cannot compute missing work: {missing}')
    notebooks = {}
    for stage in ('S06', 'S07'):
        accepted = json.loads((out / f'{stage}_ACCEPTANCE.json').read_text(encoding='utf-8'))
        presentation_path = out / f'{stage}_notebooks.json'
        presentation = json.loads(presentation_path.read_text(encoding='utf-8'))
        if (accepted['status'] != 'accepted_provisional' or accepted['full_scientific_acceptance']
                or accepted['computational_checkpoint_sha256'] != sha256(markers[stage])
                or accepted['notebook_marker_sha256'] != sha256(presentation_path)
                or presentation['computational_checkpoint'] != sha256(markers[stage])):
            raise RuntimeError(f'{stage} acceptance no longer matches the saved checkpoints')
        for path, digest in presentation['notebooks'].items():
            notebook_path = ROOT / path
            if not notebook_path.is_file() or sha256(notebook_path) != digest:
                raise RuntimeError(f'Executed notebook changed or missing: {path}')
            notebook = json.loads(notebook_path.read_text(encoding='utf-8'))
            cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
            if any(c.get('execution_count') is None or any(o.get('output_type') == 'error'
                   for o in c.get('outputs', [])) for c in cells):
                raise RuntimeError(f'Executed notebook incomplete: {path}')
            notebooks[path] = len(cells)
    verify_environment(reports)
    verify_inputs(reports)
    for stage in markers:
        run_stage(stage, config)  # all seven checkpoints are mandatory above; incompatible caches raise
    return dict(status='verified_provisional', full_scientific_acceptance=False,
                checkpoints={stage: sha256(path) for stage, path in markers.items()},
                executed_notebook_code_cells=notebooks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=ROOT / 'configs/agro_rain_final.json')
    parser.add_argument('--through', choices=[f'S{i:02}' for i in range(1, 8)], default='S06')
    read_only = parser.add_mutually_exclusive_group()
    read_only.add_argument('--plan-s07', action='store_true', help='Read-only fit inventory; no training or inference')
    read_only.add_argument('--verify-only', action='store_true',
                           help='Verify accepted provisional S01-S07 outputs; refuse missing work, no execution')
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    with config_path.open(encoding='utf-8') as stream:
        config = json.load(stream)
    reports, processed = revision_paths(config['run_id'])
    if args.verify_only:
        print(json.dumps(verify_only(config), indent=2))
        return
    if args.plan_s07:
        from dlnn.evaluation import fit_plan
        print(json.dumps(fit_plan(config), indent=2))
        return
    execution_reports = s06_outputs(config, reports, processed)[0] if args.through >= 'S06' else reports
    execution_reports.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    os.environ.update(TF_NUM_INTRAOP_THREADS='2', TF_NUM_INTEROP_THREADS='1', OMP_NUM_THREADS='2')
    os.environ['AGRO_RAIN_CONFIG'] = str(config_path)
    with runner_lock(reports), (execution_reports / f'{args.through}_execution.log').open('a', encoding='utf-8') as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            state = dict(pid=os.getpid(), through=args.through, started_utc=stamp(), state='running',
                         profile=s06_controls(config)['profile'])
            atomic_json(execution_reports / 'runner_state.json', state)
            print(f'Runner started {state["started_utc"]} PID{os.getpid()}', flush=True)
            try:
                verify_environment(reports)
                verify_inputs(reports)
                for i in range(1, int(args.through[1:]) + 1):
                    state['stage'] = f'S{i:02}'
                    atomic_json(execution_reports / 'runner_state.json', state)
                    run_stage(state['stage'], config)
                if args.through >= 'S06':
                    execute_point_notebooks(reports, config)
                if args.through == 'S07':
                    execute_evaluation_notebooks(reports, config)
                state.update(state='complete', finished_utc=stamp())
                print('Requested stages and notebook execution completed.', flush=True)
            except BaseException as exc:
                state.update(state='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                             finished_utc=stamp(), error=repr(exc))
                traceback.print_exc()
                raise
            finally:
                atomic_json(execution_reports / 'runner_state.json', state)


if __name__ == '__main__':
    main()
