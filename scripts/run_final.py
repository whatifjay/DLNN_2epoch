"""Execute approved scientific slices in order; Git delivery stays agent-controlled."""
import argparse
import json

from dlnn.paths import ROOT, revision_paths
from dlnn.revision import run_stage, sha256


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=ROOT / 'configs/agro_rain_final.json')
    parser.add_argument('--through', choices=[f'S{i:02}' for i in range(1, 9)], default='S08')
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as stream:
        config = json.load(stream)
    reports, _ = revision_paths(config['run_id'])
    verify_inputs(reports)
    for i in range(1, int(args.through[1:]) + 1):
        run_stage(f'S{i:02}', config)


if __name__ == '__main__':
    main()
