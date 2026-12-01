"""Verify sealed artifacts or rerun the locked scientific pipeline in a fresh directory."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import datetime

ROOT = Path(__file__).resolve().parents[1]
PY = '/home/share/huadjyin/home/c-zhaochenyu/miniforge3/envs/nicheflow/bin/python'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def verify():
    manifest = json.loads((ROOT / 'ARTIFACT_SHA256.json').read_text())
    failed = [name for name, expected in manifest.items()
              if not (ROOT / name).is_file() or sha(ROOT / name) != expected]
    if failed:
        raise RuntimeError('Missing/changed artifacts: ' + ', '.join(failed))
    print('VERIFIED', len(manifest), 'sealed artifacts; no numerical or official job run')

def fresh(destination):
    dst = Path(destination).expanduser().absolute()
    if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
        raise RuntimeError('Fresh output directory must be empty: ' + str(dst))
    if dst.resolve() == ROOT:
        raise RuntimeError('Cannot rerun into sealed original output')
    dst.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dst).free < 15 * 1024**3:
        raise RuntimeError('Fresh run needs 15GiB free, including enforced 10GiB reserve')
    shutil.copytree(ROOT / 'src', dst / 'src')
    shutil.copytree(ROOT / 'champion', dst / 'champion')
    shutil.copy2(ROOT / 'reproduce.sh', dst / 'reproduce.sh')
    for name in ('configs', 'evidence', 'logs', 'manifests', 'experiments', 'predictions'):
        (dst / name).mkdir(exist_ok=True)
    for name in ('EXPERIMENT_PROTOCOL.json', 'CODE_LOCK.json', 'ROUND2_PROTOCOL.json',
                 'TANGENT_PROTOCOL.json', 'REDTEAM_CORRECTIONS.json'):
        shutil.copy2(ROOT / 'configs' / name, dst / 'configs' / name)
    # Preserve original public/method/synthetic audit evidence as evidence.
    # It is copied, not relabeled as newly executed in this fresh scientific run.
    static = ['METRIC_REDTEAM.json', 'RULES_AGENT_COMPLIANCE.md',
              'OT_METHOD_AND_SYNTHETIC.json', 'METHOD_ADAPTATION_NOTES.md']
    static += [p.name for p in (ROOT / 'evidence').glob('*.public.txt')]
    static += [p.name for p in (ROOT / 'evidence').glob('*.fetch.json')]
    for name in static:
        path = ROOT / 'evidence' / name
        if path.exists():
            shutil.copy2(path, dst / 'evidence' / name)
    shutil.copy2(ROOT / 'manifests/CHAMPION_ANCESTRY_COPY.json',
                 dst / 'manifests/CHAMPION_ANCESTRY_COPY.json')
    with (dst / 'manifests/FRESH_RUN_BINDING.json').open('x') as f:
        json.dump(dict(original=str(ROOT), source_hashes={p.name: sha(p) for p in (ROOT/'src').glob('*.py')},
                       static_evidence_copied=True, official_calls=0,
                       scientific_rerun='Not a claim of original historical agent-track autonomy'), f, indent=2)
    env = os.environ.copy()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[name] = '1'
    def job(args, log):
        command = [PY, '-B', *args]
        print('RUN', command, flush=True)
        with (dst / 'logs' / log).open('x') as stream:
            result = subprocess.run(command, cwd=dst, env=env, stdout=stream, stderr=subprocess.STDOUT)
        with (dst / 'manifests/PIPELINE_COMMANDS.jsonl').open('a') as f:
            f.write(json.dumps(dict(command=command, exitcode=result.returncode, log=log,
                                    time=datetime.datetime.now(datetime.timezone.utc).isoformat())) + '\n')
        if result.returncode:
            raise RuntimeError('Job failed; preserve logs: ' + log)
    job(['src/audit_champion.py'], 'audit_champion.log')
    job(['src/train_candidates.py', 'H2'], 'train_H2.log')
    job(['src/evaluate.py', 'H2'], 'evaluate_H2_initial.log')
    job(['src/run_pipeline.py'], 'pipeline.log')
    # strict_de_check maintains its own independent detail log.
    job(['src/strict_de_check.py'], 'strict_de_launcher.log')
    job(['src/refine_de_proof.py'], 'de_BH_proof.log')
    job(['src/generate_final_h4.py'], 'generate_final_h4.log')
    job(['src/de_programs.py'], 'de_programs.log')
    # Finalizer hashes all files, so do not keep a changing log open around it.
    subprocess.run([PY, '-B', 'src/summarize_v10.py'], cwd=dst, env=env, check=True)
    subprocess.run([PY, '-B', 'src/reproduce_run.py', 'verify'], cwd=dst, env=env, check=True)

if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] == 'verify':
        verify()
    elif len(sys.argv) == 3 and sys.argv[1] == 'fresh':
        fresh(sys.argv[2])
    else:
        raise SystemExit('Usage: reproduce.sh verify | reproduce.sh fresh NEW_EMPTY_DIRECTORY')
