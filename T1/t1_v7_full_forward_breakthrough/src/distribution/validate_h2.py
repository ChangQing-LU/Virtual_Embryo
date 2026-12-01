"""Check sealed H2 arrays and summarize source realization; no target reads."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,csv,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import core
import numpy as np
OUT=core.ROOT/'experiments/D_distribution'


def main():
    index=json.loads((OUT/'PACKET_INDEX_READY.json').read_text())
    with (OUT/'H2_MOMENT_COVARIANCE_REALIZATION.csv').open() as f:
        rows=list(csv.DictReader(f))
    with np.load(OUT/'H2_FULL_SOURCE_FIT.npz',allow_pickle=False) as z:
        features=z['features'].copy()
    payload={}
    for packet in index['packets']:
        path=Path(packet['filepath'])
        assert core.sha(path)==packet['sha256']
        with np.load(path,allow_pickle=False) as z:
            payload[packet['variant']]={k:z[k] for k in ('prediction','rows','ids','labels')}
    print('PACKET_HASHES_VERIFIED_WAITING_NUMERIC_LOCK',flush=True)
    with core.numeric_lock():
        control=payload['D_IDENTITY'];base=control['prediction']
        selected=np.zeros(32285,bool);selected[features]=True
        checks={}
        for variant,p in payload.items():
            y=p['prediction']
            for k in ('rows','ids','labels'):
                np.testing.assert_array_equal(p[k],control[k])
            assert len(np.unique(p['rows']))==len(p['rows'])
            assert np.array_equal(y==0,base==0)
            assert np.array_equal(y[:,~selected],base[:,~selected])
            integ=core.integrity(y,p['ids'])
            checks[variant]=dict(**integ,donor_order_equal=True,zero_pattern_equal=True,
                unselected_genes_bitwise_equal=True,changed_elements=int(np.count_nonzero(y!=base)),
                selected_RMS_change=float(np.sqrt(np.mean((y[:,features]-base[:,features])**2))))
            if variant!='D_IDENTITY':
                assert checks[variant]['changed_elements']>0
        assert not np.array_equal(payload['D1_DIAGONAL']['prediction'],payload['D2_LOWRANK']['prediction'])
        diagnostic=[]
        metrics=('mean_RMSE_to_unprojected_intention','variance_relative_error_to_unprojected_intention',
            'rank8_covariance_relative_error_to_unprojected_intention')
        for intended in ('D1','D2'):
            for candidate in ('IDENTITY',intended):
                part=[r for r in rows if r['intended_variant']==intended and r['candidate']==candidate]
                diagnostic.append(dict(intended_variant=intended,candidate=candidate,states=len(part),
                    **{'equal_state_median_'+m:float(np.median([float(r[m]) for r in part])) for m in metrics}))
        report=dict(status='PASS',packets=checks,source_only_realization=diagnostic,
            target_arrays_read=False,official_calls=0,evaluator_imported=False,
            independent_biological_validation=False,future_scoring_improvement=None,
            interpretation='These errors quantify realization of a prescribed source-trained transform only; target forecasting value is left to main.')
    core.json_out(OUT/'H2_VALIDATION.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
