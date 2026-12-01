"""Seal immutable completed outputs; verify never changes sealed files."""
from pathlib import Path
import hashlib,json,sys
R=Path(__file__).resolve().parents[1]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def files():return [p for p in sorted(R.rglob('*')) if p.is_file() and p.name!='ARTIFACT_SHA256.json' and p.name!='numeric.lock']
def main():
    dest=R/'ARTIFACT_SHA256.json'
    if sys.argv[1]=='seal':
        assert not dest.exists();items={str(p.relative_to(R)):sha(p) for p in files()}
        with dest.open('x') as f:json.dump(items,f,ensure_ascii=False,indent=2)
        print('SEALED',len(items))
    else:
        expected=json.loads(dest.read_text());wrong=[]
        for path,h in expected.items():
            p=R/path
            if not p.is_file() or sha(p)!=h:wrong.append(path)
        extra=sorted(set(str(p.relative_to(R)) for p in files())-set(expected))
        print(json.dumps(dict(status='PASS' if not wrong and not extra else 'FAIL',checked=len(expected),mismatches=wrong,unsealed_files=extra)))
        if wrong or extra:sys.exit(1)
if __name__=='__main__':main()
