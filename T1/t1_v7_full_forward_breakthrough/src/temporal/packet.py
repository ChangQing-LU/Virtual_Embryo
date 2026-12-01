"""Read sealed temporal predictor packets without opening target data."""
from __future__ import annotations
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import argparse, hashlib, json
from pathlib import Path

DEFAULT_INDEX=Path(__file__).resolve().parents[2]/'experiments/A_temporal/packet_index.json'

def file_sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def load_packet(window,variant='context_rank4',index_path=DEFAULT_INDEX):
    """Return source-only gene-space arrays after checking immutable packet hash.

    No evaluator/core imports. Does I/O and SHA256 only; numerical consumers
    acquire the common numeric.lock around their own arithmetic.
    """
    import numpy as np
    index=json.loads(Path(index_path).read_text())
    matches=[x for x in index['packets'] if x['window']==window and x['variant']==variant]
    if len(matches)!=1 or matches[0]['status']!='SEALED':
        raise RuntimeError(f'Exactly one sealed packet required: {window}/{variant}')
    entry=matches[0]
    seal=json.loads(Path(entry['seal_path']).read_text())
    if not seal['prediction_sealed_before_target_scoring'] or seal['input_provenance']['target_arrays_read']:
        raise PermissionError('Packet has invalid no-target seal')
    expected_origin={'H1':8.5,'H2':9.5,'H3':8.5}[window]
    if seal['origin']!=expected_origin or seal['input_provenance']['latest_input_stage']>expected_origin:
        raise PermissionError('Packet violates historical origin cutoff')
    if file_sha256(entry['filepath'])!=entry['packet_sha256'] or seal['packet_sha256']!=entry['packet_sha256']:
        raise ValueError('Sealed packet hash mismatch')
    with np.load(entry['filepath'],allow_pickle=False) as z:
        result={k:z[k] for k in z.files}
    if result['delta_gene'].shape!=(32285,) or result['feature_mask'].shape!=(32285,):
        raise ValueError('Official gene-space shape mismatch')
    result['seal']=seal
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('window',choices=('H1','H2','H3'))
    parser.add_argument('--variant',default='context_rank4')
    parser.add_argument('--index',type=Path,default=DEFAULT_INDEX)
    args=parser.parse_args()
    result=load_packet(args.window,args.variant,args.index)
    print(json.dumps(dict(window=args.window,variant=args.variant,
        filepath=result['seal']['packet_path'],packet_sha256=result['seal']['packet_sha256'],
        delta_field='delta_gene',mask_field='feature_mask',genes_field='genes',
        shape=list(result['delta_gene'].shape),status='SEALED_NO_TARGET_INPUTS'),indent=2))

if __name__=='__main__':
    main()
