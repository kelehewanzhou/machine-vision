"""TestA 批量实验的离线检查：不调用真实模型，不消耗API。"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments import run_testA_batch as runner


def sample(tmp: Path, n=2):
    (tmp / 'data/testA').mkdir(parents=True)
    (tmp / 'data/annotations').mkdir(parents=True)
    groups, labels = [], []
    for k in range(1, n + 1):
        gid = f'A{k:02d}'
        images = []
        d = tmp / 'data/testA/prepared' / gid
        d.mkdir(parents=True)
        for i in range(1, 3):
            f = d / f'img{i:03d}.png'
            f.write_bytes(b'fake-image-for-mock-only')
            images.append({'group_id': gid, 'image_id': f'{gid}_img{i:03d}',
                           'image_path': f'data/testA/prepared/{gid}/img{i:03d}.png'})
        groups.append({'group_id': gid, 'images': images})
        labels.append({'group_id': gid, 'best_image_ids': [f'{gid}_img002'], 'disputed': False})
    (tmp / 'data/testA/manifest.json').write_text(json.dumps({
        'schema_version': '1.0', 'dataset_id': 'testA', 'groups': groups
    }), encoding='utf-8')
    (tmp / 'data/annotations/testA_gt_labels.json').write_text(json.dumps({
        'schema_version': '1.0', 'dataset_id': 'testA', 'label_type': 'ground_truth_candidate', 'groups': labels
    }), encoding='utf-8')


def fake_config(overrides):
    return {'score': {'weights': {'sharpness': .25, 'exposure': .2, 'color': .15,
                                  'aesthetic': .2, 'composition': .2}},
            'vlm': {'backend_options': {'endpoint_env': 'PHOTO_VLM_ENDPOINT',
                                       'api_key_env': 'PHOTO_VLM_API_KEY'}},
            'rank': {'top_k': 3, 'score_gap_threshold': 5.0, 'vlm_confidence_threshold': 0.7}}


def fake_pipeline(group_id, images, config=None, *, run_id=None, progress=None, cancel=None):
    assert all(r['image_id'].startswith(group_id + '_') for r in images)
    assert all('GT' not in r['image_path'].upper() for r in images)
    winner = images[-1]['image_id'] if config['vlm']['enabled'] else images[0]['image_id']
    return {'status': 'partial', 'data': {'scene': {
        'group_id': group_id, 'mode': config['mode'], 'selected_image_id': winner,
        'vlm_applied': config['vlm']['enabled'],
        'comparisons': ([{'status':'ok'}] if config['vlm']['enabled'] else [])},
        'artifacts': {'result_path': f'outputs/{run_id}/scenes/{group_id}/result.json'}},
        'errors': []}


def test_read_input_groups_keeps_manifest_ids(monkeypatch, tmp_path):
    sample(tmp_path)
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    known, groups = runner.read_input_groups(tmp_path / 'data/testA/manifest.json')
    assert len(groups) == 2
    assert groups[0][1][1]['image_id'] == 'A01_img002'
    assert len(known['A01']) == 2


def test_incomplete_run_not_reported_as_final(monkeypatch, tmp_path):
    sample(tmp_path)
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    args = runner.argument_parser().parse_args(['--vlm', 'off', '--limit', '1', '--tag', 'trial'])
    with patch('src.pipeline.load_config', fake_config), patch('src.pipeline.select_scene', fake_pipeline):
        out = runner.run(args)
    data = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    assert data['run_complete'] is False
    assert data['group_count_executed'] == 1
    assert data['metrics']['prediction_coverage'] == .5


def test_full_off_and_on_return_comparable_results(monkeypatch, tmp_path):
    sample(tmp_path)
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    with patch('src.pipeline.load_config', fake_config), patch('src.pipeline.select_scene', fake_pipeline):
        out1 = runner.run(runner.argument_parser().parse_args(['--vlm','off','--tag','base']))
        monkeypatch.setenv('PHOTO_VLM_ENDPOINT','https://fake.example/ignored')
        monkeypatch.setenv('PHOTO_VLM_API_KEY','sk_fake_for_unit_test')
        out2 = runner.run(runner.argument_parser().parse_args(['--vlm','on','--tag','vlm','--confirm-vlm-batch']))
    d1=json.loads((out1/'summary.json').read_text(encoding='utf-8'))
    d2=json.loads((out2/'summary.json').read_text(encoding='utf-8'))
    assert d1['run_complete'] and d2['run_complete']
    assert d1['metrics']['correct_predictions']==0
    assert d2['metrics']['correct_predictions']==2
    assert d2['vlm_success']==2


def test_batch_vlm_requires_explicit_confirmation(monkeypatch, tmp_path):
    sample(tmp_path)
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    args=runner.argument_parser().parse_args(['--vlm','on'])
    with pytest.raises(ValueError,match='confirm-vlm-batch'):
        runner.run(args)


def test_top_k_all_passes_each_group_photo_count(monkeypatch, tmp_path):
    """两个组分别3/4张，接口每组收到的 Top-K 应正好等于图片数。"""
    sample(tmp_path)
    manifest_path = tmp_path / 'data/testA/manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    counts = (3, 4)
    for group, count in zip(manifest['groups'], counts):
        gid = group['group_id']
        for n in range(3, count + 1):
            image_id = f'{gid}_img{n:03d}'
            path = f'data/testA/prepared/{gid}/img{n:03d}.png'
            (tmp_path / path).write_bytes(b'fake-image-for-mock-only')
            group['images'].append({'group_id': gid, 'image_id': image_id, 'image_path': path})
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setenv('PHOTO_VLM_ENDPOINT','https://fake.example/ignored')
    monkeypatch.setenv('PHOTO_VLM_API_KEY','sk_fake_for_unit_test')
    received = {}

    def fake_select(gid, images, config, *, run_id):
        received[gid] = config['rank']['top_k']
        return fake_pipeline(gid, images, config=config, run_id=run_id)

    args = runner.argument_parser().parse_args([
        '--vlm','on','--nima','on','--top-k-all','--weights',
        '0.4','0.1','0.1','0.1','0.3',
        '--tag','all_test','--confirm-vlm-batch'
    ])
    def fake_config_extended(overrides):
        result = fake_config(overrides)
        result['rank'].update({'score_gap_threshold':5.0, 'vlm_confidence_threshold':0.7})
        return result
    with patch('src.pipeline.load_config', fake_config_extended), patch('src.pipeline.select_scene', fake_select):
        out = runner.run(args)
    assert received == {'A01':3, 'A02':4}
    summary = json.loads((out/'summary.json').read_text(encoding='utf-8'))
    assert summary['top_k_setting'] == 'all_photos'
    assert summary['top_k_by_group'] == {'A01':3, 'A02':4}
    assert summary['max_possible_vlm_pairs'] == 5
    with (out/'predictions.csv').open(encoding='utf-8-sig') as f:
        import csv
        rows=list(csv.DictReader(f))
    assert [int(r['top_k']) for r in rows] == [3,4]
