"""Prepare and run the selected D-FINE/G5 and RT-DETR size evaluations."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from size_eval import COCO_NAMES


def read_json(path):
    return json.loads(Path(path).read_text())


def prepare(root, archive, rtdetr, nproc=4):
    records = []
    for model in read_json(archive / 'index.json')['models']:
        directory = archive / model['id']
        records.append(dict(
            id=model['id'], title=model['title'], family='dfine', dataset=model['dataset'],
            source_dir=str(directory / 'source'), workdir=str(directory),
            config=str(directory / 'archive_eval.yml'),
            checkpoint=str(directory / model['checkpoint']), weights=model['weights'],
            seed=model['seed'], nproc=model['eval_world_size'],
            eval_batch=model['eval_global_batch'] // model['eval_world_size'],
            python_bin='/home/zzy/.conda/envs/dfine/bin/python',
            expected_metrics_percent=dict(zip(COCO_NAMES, model['evaluation']['metrics_percent'])),
            control_source=str(archive / 'results.json')))
    verification = archive / 'desired_results_12floor/verification_20261021_142647'
    for name in ('uavswarm_dfine', 'visdrone_g5_ddf_off'):
        model = read_json(verification / name / 'manifest.json')
        measured = read_json(verification / name / 'evaluation/metrics.json')
        records.append(dict(
            id='12floor_' + name, title='12floor ' + name, family='dfine',
            dataset=model['dataset'], source_dir=model['source'],
            workdir=str(verification / name), config=model['config'],
            checkpoint=model['checkpoint'], weights=model['weights'], seed=model['evaluation_seed'],
            nproc=model['nproc'], eval_batch=model['batch'] // model['nproc'],
            python_bin='/home/zzy/.conda/envs/dfine/bin/python',
            expected_metrics_percent=dict(zip(COCO_NAMES, measured['metrics_percent'])),
            original_training_metrics_percent=dict(zip(COCO_NAMES, model['expected_metrics_percent'])),
            control_source=str(verification / name / 'evaluation/metrics.json'),
            note='Control uses the measured archive evaluation; original training AP differed.'))
    for batch in ('controlled_20261021_150620', 'controlled_seed1_20261022_101541',
                  'controlled_seed2_20261022_143909'):
        base = rtdetr / 'rtdetr_pytorch/experiments' / batch
        for summary in sorted((base / 'results').glob('*/summary.json')):
            previous = read_json(summary)
            name = summary.parent.name
            records.append(dict(
                id='rtdetr_' + name, title='RT-DETR ' + name, family='rtdetr',
                dataset=previous['dataset'], source_dir=str(base / 'source'),
                workdir=str(base / 'source'), config=str(base / 'configs' / (name + '.yml')),
                checkpoint=str(summary.parent / 'best.pth'), weights='ema',
                seed=int(name.rsplit('seed', 1)[1]), nproc=8,
                eval_batch=8 if previous['dataset'] == 'uavswarm' else 4,
                python_bin='/home/zzy/.conda/envs/rtdetr/bin/python',
                expected_metrics_percent={k: previous[k] * 100
                                          for k in ('AP', 'AP50', 'AP75', 'APsmall')},
                control_source=str(summary)))
    for record in records:
        record['archive_nproc'] = record['nproc']
        record['nproc'] = nproc
        for key in ('source_dir', 'workdir', 'config', 'checkpoint', 'python_bin'):
            if not Path(record[key]).exists():
                raise FileNotFoundError(f'{record["id"]}: {key}={record[key]}')
    if len(records) != 15:
        raise ValueError(f'Expected 15 archived evaluations, found {len(records)}')
    root.mkdir(parents=True, exist_ok=False)
    (root / 'records').mkdir()
    for record in records:
        (root / 'records' / (record['id'] + '.json')).write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    (root / 'manifest.json').write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
    print(f'Prepared {len(records)} evaluations in {root}')


def summarize(root, records):
    rows, details = [], []
    for record in records:
        output = root / record['id']
        metrics = output / 'size_metrics.json'
        if not metrics.exists() or (output / 'failed.txt').exists():
            rows.append({'id': record['id'], 'dataset': record['dataset'], 'status': 'failed'})
            continue
        data = read_json(metrics)
        details.append(data)
        a, c = data['aitod_maxdets_1500'], data['coco_percent']
        rows.append(dict(id=record['id'], dataset=record['dataset'],
                         status='ok' if data['control_matches'] else 'control_differs',
                         COCO_AP=c['AP'], COCO_AP_delta=data['control_delta_percent'].get('AP'),
                         AP=a['AP'], APvt=a['APvt'], APt=a['APt'], APs=a['APs'], APm=a['APm'],
                         APvt_100=data['aitod_maxdets_100']['APvt'],
                         gt_verytiny=data['noncrowd_annotation_counts']['verytiny']))
    (root / 'results.json').write_text(json.dumps(details, ensure_ascii=False, indent=2) + '\n')
    fields = ['id', 'dataset', 'status', 'COCO_AP', 'COCO_AP_delta',
              'AP', 'APvt', 'APt', 'APs', 'APm', 'APvt_100', 'gt_verytiny']
    with (root / 'results.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# 归档模型 AI-TOD 尺度补评', '',
             '原验证集、原预测Top300；APvt/APt/APs/APm采用maxDets=1500，APvt@100用于原上限对照。',
             '单位为AP点；—表示无有效目标或未完成。具体路径、权重类型与控制差值见results.json。', '',
             '| 模型 | 状态 | COCO AP | APvt | APt | APs | APm | APvt@100 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        values = [row['id'], row['status']]
        values += ['—' if row.get(k) is None else f'{row[k]:.4f}'
                   for k in ('COCO_AP', 'APvt', 'APt', 'APs', 'APm', 'APvt_100')]
        lines.append('| ' + ' | '.join(values) + ' |')
    (root / 'README.md').write_text('\n'.join(lines) + '\n')
    return rows


def run(root):
    records = read_json(root / 'manifest.json')
    failed = False
    runner = Path(__file__).with_name('size_eval.py')
    for record in records:
        output = root / record['id']
        output.mkdir(exist_ok=False)
        command = [record['python_bin'], '-m', 'torch.distributed.run', '--standalone',
                   '--nnodes=1', '--nproc_per_node=' + str(record['nproc']), str(runner),
                   '--record', str(root / 'records' / (record['id'] + '.json')),
                   '--output-dir', str(output)]
        (output / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
        print('Starting:', record['id'], flush=True)
        env = dict(os.environ, PYTHONHASHSEED=str(record['seed']), PYTHONDONTWRITEBYTECODE='1')
        with (output / 'console.log').open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            failed = True
            (output / 'failed.txt').write_text(f'exit_code={result.returncode}\n')
        print('Finished:', record['id'], 'exit=', result.returncode, flush=True)
        summarize(root, records[:records.index(record) + 1])
    rows = summarize(root, records)
    print(json.dumps(rows, ensure_ascii=False, indent=2), flush=True)
    return int(failed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--nproc', type=int, default=4, choices=range(1, 9))
    parser.add_argument('--summarize', action='store_true')
    parser.add_argument('--archive-root', type=Path, default=Path('/cluster/home/zzy/D-FINE/desired_results'))
    parser.add_argument('--rtdetr-root', type=Path, default=Path('/home/zzy/projects/occ_study/RT-DETR'))
    args = parser.parse_args()
    root = args.output_root.resolve()
    if args.prepare:
        prepare(root, args.archive_root, args.rtdetr_root, args.nproc)
    elif args.summarize:
        summarize(root, read_json(root / 'manifest.json'))
    else:
        sys.exit(run(root))
