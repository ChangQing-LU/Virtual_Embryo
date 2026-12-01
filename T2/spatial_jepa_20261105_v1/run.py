"""Immutable isolated CPU experiment; all predictions precede any target scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
HOME = Path.home()
PARENT = HOME / 'projects/T2/external_pretrain_20261105_v2'
CODE = ['run.py', 'graph_model.py', 'objectives.py', 'experiment.py', 'reporting.py', 'check_core.py']
FOLDS = ['heart_interp', 'embryo', 'heart_extrap']


def read(p):
    return json.loads(p.read_text())


def write(p, value):
    with p.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def lock():
    files = [ROOT / name for name in CODE] + [ROOT / 'PLAN.json']
    files += list((ROOT/'configs').glob('*.json')) + list((ROOT/'snapshot/src').rglob('*.py'))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def initialize():
    if (ROOT/'PLAN.json').exists():
        raise FileExistsError('Run ID already initialized')
    for name in ['configs', 'logs', 'generation', 'evaluation', 'report']:
        (ROOT/name).mkdir()
    shutil.copytree(PARENT/'snapshot/src', ROOT/'snapshot/src', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for fold in FOLDS:
        for suffix in ['', '_evaluation']:
            shutil.copyfile(PARENT/f'configs/{fold}{suffix}.json', ROOT/f'configs/{fold}{suffix}.json')
    plan = {
        'registered_utc': datetime.now(timezone.utc).isoformat(), 'parent_run': str(PARENT),
        'data_root': str(HOME/'datasets'), 'folds': FOLDS, 'training_seeds': [11, 37],
        'output_seeds': [20261006, 20261007], 'cohort_seed': 9031, 'cohort_per_stage': 4096,
        'pretrain_steps': 1200, 'task_steps': 600, 'patch_cells': 128, 'task_batch': 128,
        'auxiliary_weight': .25, 'expected_predictions_per_fold': 50, 'expected_predictions': 150, 'expected_scores': 300,
        'architecture': 'two-layer invariant scalar / equivariant vector graph encoder, k12/k48 messages; contiguous target16 + halo16 masked in patch128; frozen graph backbone, time/stage/logRMS conditional heads',
        'ablations': {'jepa': ['spatial', 'expression', 'geometry', 'full'],
                      'direct': ['spatial', 'expression', 'geometry', 'full'], 'shuffled': ['spatial', 'full']},
        'direct_control': 'same graph architecture and pretraining steps; predict fixed source PCA64 rather than EMA latent',
        'source_policy': 'exact same official two-endpoint datasets as frozen parent per fold; no new external data; target H5AD masked by OS during generation',
        'data_split': 'pretext lower70% PCA-axis spatial region vs upper20%, buffer10%; task heads on disjoint random whole-source cell pools, graph frozen; no biological replicate claim',
        'task_loss': 'four normalized surrogate families averaged; normalizers from source-to-source copy losses only; true eight metrics scored unchanged',
        'temporal_jepa': 'time-conditioned latent set prediction targets frozen spatial encoder on other legal source stage; MMD loss weight0.2/0.02, disabled for direct controls; readouts consume predicted future latent',
        'state_mass_readout': 'bounded union of two frozen baseline donor pools; Gumbel weighted selection without replacement; uniform same-pool control',
        'expression_readout': 'direct source-to-target gene program prediction replaces baseline forecast, avoiding double application to O037',
        'geometry_readout': 'predict normalized point shape from source slot positions and equivariant vector basis; independent logRMS target; shape head changes whole coordinate multiset',
        'gate': 'In BOTH scoring cohorts vs PCA240, matched expression JEPA and matched same-variant direct: EVERY training/output pair gate total positive and each of four group MEANS nondecreasing. Zero regression tolerance. Fixed-pointset candidates share PCA geometry skills for the gate; all raw scores preserved.',
        'conditional_confirmation': {'training_seed': 73, 'trigger': 'screen_pass_requires_seed73_confirmation',
                                     'policy': 'A separate fixed-hyperparameter seed73 confirmation is required before promotion if any primary candidate passes; no best-seed selection.'},
        'resources': {'parallel_workers': 2, 'threads_per_worker': 2, 'address_space_gib': 16, 'free_floor_gib': 28},
        'interpretation': 'staged, small-panel/source-only pilot; no future cell correspondence, no newly pretrained external atlas, no hidden-test or official returned score',
    }
    write(ROOT/'PLAN.json', plan)
    write(ROOT/'SOURCE_LOCK.json', lock())


def verify():
    if lock() != read(ROOT/'SOURCE_LOCK.json'):
        raise ValueError('Frozen source/configuration changed')


def evaluate(fold):
    from embryo_jepa.release_evaluation import prepare, score_predictions
    from embryo_jepa.artifacts import write_json
    run = ROOT/'generation'/fold
    complete = read(run/'GENERATE_COMPLETE.json')
    assert len(complete['predictions']) == read(ROOT/'PLAN.json')['expected_predictions_per_fold']
    assert sha(run/'INPUTS.json') == complete['input_sha256']
    assert sha(run/'generation_access.jsonl') == complete['access_sha256']
    records = []
    for item in complete['predictions']:
        path = run/'predictions'/item['file']
        if sha(path) != item['sha256'] or sha(path.with_suffix('.support.npz')) != item['support_sha256']:
            raise ValueError('Frozen candidate changed')
        records.append({'name': path.stem, 'path': str(path), 'sha256': item['sha256'],
                        'method': item['method'], 'generation_seed': item['seed']})
    for phase, protocol in read(ROOT/f'configs/{fold}_evaluation.json').items():
        if sha(Path(protocol['target'])) in complete['source_sha256']:
            raise ValueError('Target entered source roles')
        context = prepare(protocol, ROOT/'evaluation'/phase/fold)
        summary = score_predictions(context, records)
        write_json(context.output/'SUMMARY.json', summary)


def invoke(command, argument=None):
    plan = read(ROOT/'PLAN.json')
    if shutil.disk_usage(ROOT).free < plan['resources']['free_floor_gib'] * 2**30:
        raise RuntimeError('Shared disk below registered free floor')
    allowed = set()
    if command == 'generate':
        allowed = {(HOME/'datasets'/q['file']).resolve() for q in read(ROOT/f'configs/{argument}.json')['inputs'].values()}
    wrapper = ['/usr/bin/bwrap', '--ro-bind', '/', '/', '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp',
               '--unshare-net', '--die-with-parent', '--bind', str(ROOT), str(ROOT)]
    if command != 'evaluate':
        for p in (HOME/'datasets').rglob('*.h5ad'):
            if p.is_file() and p.resolve() not in allowed:
                wrapper += ['--ro-bind', '/dev/null', str(p)]
    name = command + ('_' + argument if argument else '')
    print('START '+name, flush=True)
    with (ROOT/'logs'/f'{name}.log').open('xb') as log:
        result = subprocess.run(wrapper + [sys.executable, '-B', str(__file__), command] + ([argument] if argument else []),
                                stdout=log, stderr=subprocess.STDOUT, timeout=7200,
                                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
                                     **{k: '2' for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']}})
    if result.returncode:
        raise RuntimeError(f'{name} exited {result.returncode}')
    print('DONE '+name, flush=True)


def controller():
    verify()
    write(ROOT/'OWNER.json', {'pid': os.getpid(), 'host': socket.gethostname(), 'started_utc': datetime.now(timezone.utc).isoformat()})
    try:
        invoke('check')
        for command in ['generate', 'evaluate']:
            with ThreadPoolExecutor(max_workers=2) as executor:
                pending = [executor.submit(invoke, command, fold) for fold in FOLDS]
                for task in pending:
                    task.result()
        verify()
        from reporting import report
        report(ROOT)
        write(ROOT/'COMPLETE.json', {'completed_utc': datetime.now(timezone.utc).isoformat(),
                                    'metrics_sha256': sha(ROOT/'report/METRICS.csv')})
    except BaseException as error:
        write(ROOT/'FAILED.json', {'type': type(error).__name__, 'error': str(error)})
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['init', 'run', 'check', 'generate', 'evaluate'])
    parser.add_argument('argument', nargs='?')
    args = parser.parse_args()
    if socket.gethostname() != 'cyclone001-agent-56':
        raise RuntimeError('Use the designated compute node')
    if args.command == 'init':
        initialize()
        return
    sys.path.insert(0, str(ROOT/'snapshot/src'))
    if args.command == 'run':
        controller()
        return
    resource.setrlimit(resource.RLIMIT_AS, (16 * 2**30, 16 * 2**30))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    verify()
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.command == 'check':
        from check_core import main as check
        check()
    elif args.command == 'generate':
        from experiment import generate
        generate(ROOT, read(ROOT/'PLAN.json'), args.argument)
    else:
        evaluate(args.argument)


if __name__ == '__main__':
    main()
