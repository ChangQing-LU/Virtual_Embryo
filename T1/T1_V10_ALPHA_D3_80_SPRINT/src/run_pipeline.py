"""Serial numerical jobs; may wait for the already-running first H2 scorer."""
import os,sys,fcntl,subprocess,json,datetime
from pathlib import Path
R=Path(__file__).resolve().parents[1]
PY='/home/share/huadjyin/home/c-zhaochenyu/miniforge3/envs/nicheflow/bin/python'
def job(args,log):
    command=[PY,'-B',*args]
    print('START',datetime.datetime.now().isoformat(),command,flush=True)
    with (R/'logs'/log).open('x') as f:
        r=subprocess.run(command,cwd=R,stdout=f,stderr=subprocess.STDOUT)
    with (R/'manifests/PIPELINE_COMMANDS.jsonl').open('a') as f:
        f.write(json.dumps(dict(command=command,exitcode=r.returncode,log=log,time=datetime.datetime.now().isoformat()))+'\n')
    if r.returncode:raise RuntimeError(f'{args} failed; inspect {log}; do not silently retry')
    print('DONE',log,flush=True)
def main():
    # Gate solely on completion of the initial scorer, never run numerical jobs concurrently.
    with (R/'logs/numeric.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);fcntl.flock(f,fcntl.LOCK_UN)
    job(['src/round2.py','H2'],'round2_H2.log')
    job(['src/evaluate.py','H2'],'evaluate_H2_round2.log')
    for window in ('H3','H1'):
        job(['src/train_candidates.py',window],f'train_{window}.log')
        job(['src/round2.py',window],f'round2_{window}.log')
        job(['src/evaluate.py',window],f'evaluate_{window}.log')
    for window in ('H2','H3','H1'):job(['src/diagnostics.py',window],f'diagnostics_{window}.log')
    job(['src/multiobjective_selection.py'],'multiobjective.log')
    print('PIPELINE_COMPLETE',flush=True)
if __name__=='__main__':main()
