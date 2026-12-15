"""Read-only S06 evidence audit; writes acceptance evidence, never fits or infers models."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dlnn.experiments import screen_inputs
from dlnn.paths import ROOT, revision_paths
from dlnn.revision import run_stage, sha256
from dlnn.training import (
    atomic_json,
    fold_data,
    s06_controls,
    s06_marker,
    s06_outputs,
    selected_protocols,
    stamp,
)


def audit(config):
    reports, processed = revision_paths(config['run_id'])
    out, data_out = s06_outputs(config, reports, processed)
    # Reuse verification only: refuse to let run_stage execute any missing stage.
    for i in range(1, 7):
        marker = out / s06_marker(config) if i == 6 else reports / f'S{i:02}_verified.json'
        if not marker.is_file():
            raise RuntimeError(f'Missing checkpoint: {marker}; audit cannot compute it')
        run_stage(f'S{i:02}', config)
    checkpoint = out / s06_marker(config)
    notebooks = json.loads((out / 'S06_notebooks.json').read_text())
    assert notebooks['computational_checkpoint'] == sha256(checkpoint)
    for path, digest in notebooks['notebooks'].items():
        assert sha256(ROOT / path) == digest
        nb = json.loads((ROOT / path).read_text(encoding='utf-8'))
        assert all(c.get('execution_count') is not None and not any(o.get('output_type') == 'error'
                   for o in c.get('outputs', [])) for c in nb['cells'] if c['cell_type'] == 'code')
    selection = json.loads((out / 'point_selection.json').read_text())
    assert not selection['holdout_scores_accessed']
    assert selection['execution_controls'] == s06_controls(config)
    execution = json.loads((out / 'point_execution.json').read_text())
    assert execution['pre_test_freeze_sha256'] == sha256(out / 'point_selection.json')
    state = json.loads((out / 'runner_state.json').read_text())
    assert state['state'] == 'complete' and state['through'] == 'S06'
    full, splits = screen_inputs(str(processed), str(reports))
    evidence = []
    for partition, name in [('validation', 'point_oof'), ('test', 'point_test')]:
        frame = pd.read_csv(data_out / f'{name}.csv.gz', parse_dates=['day'], dtype={'station_code': str}, low_memory=False)
        assert frame.partition.eq(partition).all()
        for (identifier, method, lead, repeat), part in frame.groupby(['config_id', 'method', 'lead', 'repeat']):
            dates = splits[splits.config_id.eq(identifier)]
            expected = set(full.loc[full.day.isin(dates.loc[dates.outer_role.eq(partition), 'day']), 'sample_id'])
            assert set(part.sample_id) == expected and not part.sample_id.duplicated().any()
            assert np.isfinite(part.predicted).all() and part.predicted.ge(0).all()
        for protocol in selected_protocols(reports):
            for method in ('MLP', 'RNN'):
                assert set(frame.loc[frame.protocol.eq(protocol) & frame.method.eq(method), 'lead']) == set(config['leads'])
        truth = full.set_index('sample_id')
        np.testing.assert_allclose(frame.observed, truth.loc[frame.sample_id, 'obs_mm'], rtol=0, atol=1e-12)
        for lead, part in frame.groupby('lead'):
            np.testing.assert_allclose(part.raw, truth.loc[part.sample_id, f'rain_lead{lead}'], rtol=0, atol=1e-12)
        saved = pd.read_csv(out / f'point_{partition}_scores.csv')
        for keys, part in frame.groupby(['protocol', 'config_id', 'method', 'lead', 'repeat']):
            row = saved[saved.stratum.eq('overall')]
            for key, value in zip(['protocol', 'config_id', 'method', 'lead', 'repeat'], keys):
                row = row[row[key].eq(value)]
            assert len(row) == 1
            error = part.observed.to_numpy() - part.predicted.to_numpy()
            np.testing.assert_allclose([row.MAE.iloc[0], row.RMSE.iloc[0]],
                                       [np.abs(error).mean(), np.sqrt(np.mean(error**2))], rtol=1e-11, atol=1e-12)
        for protocol, identifier in selected_protocols(reports).items():
            part = frame[frame.protocol.eq(protocol) & frame.method.eq('MLP') & frame.lead.eq(1) & frame.repeat.eq(0)]
            dates = splits[splits.config_id.eq(identifier)]
            if partition == 'validation':
                assignment = dates[dates.outer_role.eq('validation')].set_index('day').fold
                assert part.fold.tolist() == assignment.loc[part.day].tolist()
            evidence.append(dict(protocol=protocol, partition=partition, sample_rows=len(part),
                                 dates=int(part.day.nunique()), extreme_rows=int(part.extreme.sum()),
                                 imputed_rows=int(part.imputed_day.sum())))
        assert len(frame) == execution['oof_rows' if partition == 'validation' else 'test_rows']
        del frame
    fits = pd.read_csv(out / 'point_fit_log.csv')
    for record in fits.to_dict('records'):
        meta = json.loads((reports / 'fit_cache' / f'{record["cache_id"]}.json').read_text())
        context = meta['context']
        job = dict(record)
        job.update(context)
        job.update(reports=str(reports), processed=str(processed), exclude_extremes=context.get('exclude_extremes', False))
        final = record['phase'] == 'final'
        data, masks = fold_data(job, final)
        # Reconstruct the frozen row/date masks without training or model inference.
        if 'masks' in context:
            import hashlib
            assert context['sample_ids_sha256'] == hashlib.sha256('\n'.join(data.sample_id).encode()).hexdigest()
            assert context['masks'] == {k: hashlib.sha256(np.packbits(v).tobytes()).hexdigest() for k, v in masks.items()}
        assert int(meta['fit']['best_epoch']) >= 1
        if final:
            assert record['selection_freeze_sha256'] == sha256(out / 'point_selection.json')
        else:
            history = meta['fit']['history']
            assert np.isfinite(history['loss']).all() and np.isfinite(history['val_loss']).all()
    provisional = s06_controls(config)['profile'] == 'proof_of_concept'
    result = dict(status='accepted_provisional' if provisional else 'accepted', audited_utc=stamp(),
                  computational_checkpoint_sha256=sha256(checkpoint), notebook_marker_sha256=sha256(out / 'S06_notebooks.json'),
                  profile=s06_controls(config)['profile'], full_scientific_acceptance=False,
                  fit_records=len(fits), phases=fits.phase.value_counts().to_dict(), populations=evidence,
                  checks=['all stage fingerprints/artifact/cache hashes', 'executed notebooks and hashes',
                          'exact keyed prediction populations and fold assignments', 'source observed/raw equality',
                          'all overall MAE/RMSE independently recalculated', 'all fit masks and finite histories',
                          'frozen pre-test selections; no training or inference during audit'],
                  limitations=['reduced tuning/repeats/members remain provisional' if provisional else 'S07-S09 pending',
                               'additional provisional holdout exposure; never tune full settings from these scores',
                               'B/C historical test exposure and retrospective station selection remain',
                               'internal stopping rows selected epochs; dressing on them must disclose optimism'])
    atomic_json(out / 'S06_ACCEPTANCE.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=ROOT / 'configs/agro_rain_final.json')
    args = parser.parse_args()
    audit(json.loads(Path(args.config).read_text(encoding='utf-8')))
