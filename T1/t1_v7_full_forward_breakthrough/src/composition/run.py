#!/usr/bin/env python3
"""Fit/seal quota packets; evaluate composition only in a separate invocation.

No target is opened in fit(). E12.5 is absent from every readable stage list.
"""
import os,sys,json,gc,time,hashlib,datetime
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
V7=Path(__file__).resolve().parents[2];sys.path.insert(0,str(V7/'src'))
import core
OUT=V7/'experiments/B_composition'
SNAPS=core.Y/'t1_round1/t1v5/runs/p3_score_breakthrough'
PROGRAM=('Runx1','Gata2','Tal1','Kit','Cdh5','Kdr','Pecam1','Erg','Gfi1','Gfi1b','Spi1','Itga2b')


def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def source_code():
    return {str(p):core.sha(p) for p in (Path(__file__),Path(__file__).with_name('models.py'),V7/'src/core.py')}


def snapshot_inputs(origin):
    import numpy as np
    from composition.models import parent_counts,PARENTS
    folder=SNAPS/f'snapshot_{str(origin).replace(".","_")}_v2'
    ready_path=folder/'READY.json';ready=json.loads(ready_path.read_text())
    assert float(ready['cutoff'])==origin
    hashes={str(ready_path):core.sha(ready_path)}
    def load(name,keys):
        p=folder/name;h=core.sha(p)
        assert h==ready['files'][name],('Snapshot changed',name)
        hashes[str(p)]=h
        with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in keys}
    rep=load('representation.npz',['names','panel_index'])
    names=rep['names'].astype(str).tolist();training=[];stages={}
    for stage in (8.5,9.5):
        if stage>origin:continue
        z=load(f'E{stage:.1f}_official.npz',['counts'])
        count,unknown=parent_counts(names,z['counts'])
        training.append(dict(domain='official',stage=stage,row=f'official_E{stage}',counts=count.tolist(),
                             mapped_count=float(count.sum()),unknown_count=unknown))
        stages[stage]=z
    for stage in (8.5,9.5,14.5):
        if stage>origin and stage!=14.5:continue
        z=load(f'E{stage:.1f}_external.npz',['library_counts','library_names','counts'])
        for lib,c in zip(z['library_names'],z['library_counts']):
            pc,unknown=parent_counts(names,c)
            if pc.sum()>0:
                training.append(dict(domain='external',stage=stage,row=str(lib),counts=pc.tolist(),
                                     mapped_count=float(pc.sum()),unknown_count=unknown))
    return folder,ready,rep,training,hashes


def alpha_from_legal(origin,horizon,folder,rep,hashes):
    import numpy as np
    from scipy.optimize import brentq
    from composition.models import progress,ratio_from_k,PARENTS
    fraction=horizon/(14.5-origin)
    # H1/H3 cannot use a checkpoint trained at E9.5: explicit neutral defaults.
    if origin==8.5:
        records=[dict(state=str(n),source_count=0,alpha=fraction,k=None,r=None,raw_r=None,
                      supported=False,status='DEFAULT_NO_LEGAL_PAST',origin_cutoff=origin)
                 for n in rep['names']]
        parents=[dict(parent=p,alpha=fraction,supported=False,supported_states=0,
                      default_states=sum(core.parent_of(n)==p for n in rep['names']),
                      status='DEFAULT_NEUTRAL') for p in PARENTS]
        return records,parents
    assert origin==9.5 and horizon==1.
    # Exact same historical signal as ALPHA_L1. Only ranking/default treatment changes.
    checkpoint=core.Y/'t1_round1/t1v5/runs/m1_endpoint_expression/locked_9.5_to10.5/ENDPOINT_checkpoint.npz'
    h=core.sha(checkpoint)
    assert h=='8a8ab204db170993dd4304c823eccc23d9a22be82cdf7042a2120cf10d000831'
    hashes[str(checkpoint)]=h
    with np.load(checkpoint,allow_pickle=False) as z:
        alpha=z['alpha'];counts=z['source_counts'];broad=z['source_broad'];supported=z['speed_supported']
    records=[]
    for i,(value,c,g,ok) in enumerate(zip(alpha,counts,broad,supported)):
        if ok:
            k=0. if value==fraction else float(brentq(lambda q:progress(q,fraction)-float(value),-1.5,1.5,xtol=1e-13))
            r=ratio_from_k(k)
            status='LOWER_CLIP' if abs(r-.59)<1e-12 else ('UPPER_CLIP' if abs(r-1.58)<1e-12 else 'INTERIOR')
        else:k=None;r=None;status='DEFAULT_UNSUPPORTED_NOT_MEASURED_SPEED'
        records.append(dict(state=f'prototype_{i}',source_count=int(c),broad=int(g),alpha=float(value),k=k,r=r,
                            raw_r=None,supported=bool(ok),status=status,origin_cutoff=origin,
                            alpha_status='REUSED_FROZEN_SIGNAL',kr_status='INVERTED_FROM_ALPHA_NOT_NEW_SPEED_FIT' if ok else 'NOT_IDENTIFIED'))
    mapping={'CM':2,'Endocardium':3,'Endothelial':3,'Blood':4,'NCC':5,'Epithelium':6,
             'Endoderm':6,'Hepatocyte':6,'Epicardium':7,'ST':7,'Macrophage':None}
    parents=[]
    for p in PARENTS:
        rr=[r for r in records if r['broad']==mapping[p]];ss=[r for r in rr if r['supported']]
        values=[r['alpha'] for r in ss]
        # Avoid floating weighted-average noise splitting exact clipping ties.
        value=(values[0] if len(set(values))==1 else float(np.average(values,weights=[r['source_count'] for r in ss]))) if ss else fraction
        parents.append(dict(parent=p,alpha=value,supported=bool(ss),supported_states=len(ss),
                            default_states=len(rr)-len(ss),status='SUPPORTED_ONLY_NO_DEFAULT_MIX' if ss else 'DEFAULT_NEUTRAL'))
    return records,parents


def eht_source(U,window):
    import numpy as np
    panel=core.panel();lookup={str(g):i for i,g in enumerate(panel)}
    missing=[g for g in PROGRAM if g not in lookup]
    present=[g for g in PROGRAM if g in lookup]
    mat=U['x'][:,[lookup[g] for g in present]].toarray()
    on=mat>0;ix={g:i for i,g in enumerate(present)}
    early=[g for g in ('Runx1','Gata2','Tal1') if g in ix]
    vascular=[g for g in ('Cdh5','Kdr','Pecam1','Erg') if g in ix]
    assert len(early)==3 and len(vascular)>=3
    h=on[:,[ix[g] for g in early]].sum(1)>=2
    v=on[:,[ix[g] for g in vascular]].sum(1)>=2
    both=h&v;rows=[]
    labels=U['labels']
    for s,name in enumerate(U['names']):
        mask=labels==s;n=int(mask.sum())
        r=dict(window=window,origin=core.WINDOWS[window]['origin'],state=str(name),parent=core.parent_of(name),n=n,
               hematopoietic_2of3_rate=float(h[mask].mean()),vascular_2of4_rate=float(v[mask].mean()),
               joint_rate=float(both[mask].mean()),joint_count=int(both[mask].sum()),target_used=False,
               scope='EARLY_SOURCE_NON_GLOBIN_COEXPRESSION_NOT_LINEAGE_PROOF')
        for g in present:r[f'detection_{g}']=float(on[mask,ix[g]].mean())
        rows.append(r)
    return rows,dict(program=list(PROGRAM),missing=missing,hematopoietic_rule='>=2 of Runx1,Gata2,Tal1 detected',
                     vascular_rule='>=2 of Cdh5,Kdr,Pecam1,Erg detected',globin_used=False,
                     target_Blood_used=False,fitting='NONE_PREDECLARED_MARKER_DIAGNOSTIC',
                     independence='Cells/libraries are not verified independent animals; expression coactivation does not prove EHT.')


def fit_window(window):
    import numpy as np
    from composition.models import (PARENTS,parent_counts,norm,fit_hierarchical,forecast,rank_prior,
                                     rank_log_multiplier,quota_mass)
    origin=core.WINDOWS[window]['origin'];horizon=core.WINDOWS[window]['target']-origin
    print(json.dumps(dict(event='WAITING_V7_NUMERIC_LOCK',window=window)),flush=True)
    with core.numeric_lock():
        started=time.monotonic();U=core.unit(window,0);names=U['names']
        caps=np.bincount(U['labels'],minlength=len(names));source_counts,unknown=parent_counts(names,caps)
        # Unmapped source labels retain their observed mass, never cross-stage raw-name matching.
        source=norm(source_counts)
        folder,ready,rep,training,hashes=snapshot_inputs(origin)
        assert rep['names'].astype(str).tolist()==names
        states,alpha=alpha_from_legal(origin,horizon,folder,rep,hashes)
        ranklog=rank_log_multiplier([r['alpha'] for r in alpha],[r['supported'] for r in alpha])
        for r,m in zip(alpha,ranklog):r['rank_log_multiplier']=float(m)
        model=fit_hierarchical(training)
        assert model['converged'],model
        pred1=rank_prior(source,[r['alpha'] for r in alpha],[r['supported'] for r in alpha])
        pred2=forecast(source,model,horizon)
        predictions={'B1_TIE_RANK':pred1,'B2_HIERARCHICAL':pred2,'C_PERSIST':source,
                     'C_FULL':norm(parent_counts(names,U['quotas'])[0])}
        hashes.update(U['input_hashes']);hashes[str(U['binding']['path'])]=U['binding']['sha256']
        crosswalk=core.Y/'t1_gene_direction_breakthrough_v4/src/composition.py';hashes[str(crosswalk)]=core.sha(crosswalk)
        code=source_code();directory=OUT/'sealed'/window;directory.mkdir(parents=True,exist_ok=True)
        packets=[]
        for variant,pred in predictions.items():
            q=U['quotas'].copy() if variant=='C_FULL' else core.allocate(quota_mass(names,caps,pred),caps,3000)
            rows=core.canonical(U['rows_F'],U['ids']) if variant=='C_FULL' else core.topk(U,q)
            assert len(set(rows.tolist()))==3000
            np.testing.assert_array_equal(np.bincount(U['labels'][rows],minlength=len(names)),q)
            realized=norm(parent_counts(names,q)[0])
            arrays_path=directory/f'{variant}.npz'
            core.npz_out(arrays_path,names=np.array(names,str),quotas=q,capacities=caps,rows=rows,donor_ids=U['ids'][rows],
                         parent_forecast=pred,parent_realized=realized,parent_order=np.array(PARENTS,str))
            packet=dict(schema='v7-composition-packet-v1',variant=variant,window=window,donor_seed=0,
                        origin_cutoff=origin,horizon=horizon,admitted_late_prior=14.5,total=3000,
                        names=names,quotas=q.tolist(),capacities=caps.tolist(),parent_order=list(PARENTS),
                        parent_forecast=pred.tolist(),parent_realized=realized.tolist(),target_used=False,
                        parent_probability_scope='CONDITIONAL_ON_MAPPED_ONTOLOGY',unmapped_source_fraction=float(unknown/caps.sum()),
                        unmapped_allocation='PRESERVE_SOURCE_FRACTION_AND_WITHIN_UNKNOWN_SOURCE_COUNTS',
                        arrays_filepath=str(arrays_path),arrays_sha256=core.sha(arrays_path),
                        input_hashes=hashes,code_hashes=code,sealed_utc=utc(),
                        limitations=['Development cohorts previously inspected; no blind holdout claim.',
                         'External stage and source/tissue capture confounding; no verified independent embryos.',
                         'Fine states split by current source shares; source-absent parents cannot be emitted.',
                         'Admitted E14.5 prior is future information by explicit prior exception, not origin-matched evidence.'])
            packet['semantic_content_sha256']=digest(packet)
            path=directory/f'{variant}.json';core.json_out(path,packet)
            packets.append(dict(variant=variant,window=window,filepath=str(path),field='quotas',
                                npz_filepath=str(arrays_path),npz_quota_field='quotas',npz_rows_field='rows',
                                sha256=core.sha(path),npz_sha256=core.sha(arrays_path)))
        eht,eht_protocol=eht_source(U,window)
        core.table(directory/'B3_EHT_NON_GLOBIN_SOURCE.csv',eht)
        core.json_out(directory/'B3_PROTOCOL.json',eht_protocol)
        core.table(directory/'ALPHA_STATES.csv',states);core.table(directory/'ALPHA_PARENTS.csv',alpha)
        core.json_out(directory/'B2_FIT.json',model)
        core.json_out(directory/'TRAINING_COUNTS.json',dict(rows=training,input_hashes=hashes,target_used=False))
        core.json_out(directory/'WINDOW_SEAL.json',dict(sealed_utc=utc(),window=window,packets=packets,
                      model=model,target_evaluation_started=False,seconds=time.monotonic()-started))
        print(json.dumps(dict(event='WINDOW_SEALED',window=window,packets=packets,model=model)),flush=True)
        core.unit.cache_clear();core.official.cache_clear();del U;gc.collect()
    return packets


def fit():
    index=[]
    # H2 goes first so main can integrate the applicable baseline immediately.
    for w in ('H2','H1','H3'):index.extend(fit_window(w))
    seal=dict(status='SEALED_BEFORE_TARGET_EVALUATION',sealed_utc=utc(),packets=index,
              target_used=False,all_windows=['H1','H2','H3'],hidden_E12_5_opened=False,
              code_hashes=source_code(),numeric_lock=str(V7/'logs/numeric.lock'))
    core.json_out(OUT/'sealed/ALL_SEALED.json',seal)
    core.json_out(OUT/'PACKET_INDEX_SEALED.json',seal)
    print(json.dumps(seal),flush=True)


def evaluate():
    """Post-seal parent-composition diagnostics only; no four-metric scoring."""
    import numpy as np
    from scipy.special import rel_entr
    from composition.models import parent_counts,norm,PARENTS
    sealpath=OUT/'sealed/ALL_SEALED.json';seal=json.loads(sealpath.read_text())
    assert seal['status']=='SEALED_BEFORE_TARGET_EVALUATION' and seal['target_used'] is False
    for packet in seal['packets']:assert core.sha(packet['filepath'])==packet['sha256']
    access=dict(status='POST_SEAL_TARGET_DIAGNOSTIC',began_utc=utc(),seal_sha256=core.sha(sealpath),
                target_used=True,target_stages=[9.5,10.5],purpose='Parent-composition forecast errors only; not fitting or selection.')
    core.json_out(OUT/'TARGET_DIAGNOSTIC_ACCESS.json',access)
    result=[]
    with core.numeric_lock():
        for window in ('H1','H2','H3'):
            spec=core.WINDOWS[window];x,raw,_,binding=core.official(spec['target'])
            names,counts=np.unique(raw.astype(str),return_counts=True);pc,unknown=parent_counts(names,counts)
            truth=norm(pc);total=float(counts.sum());mapped=float(pc.sum())/total
            for item in [p for p in seal['packets'] if p['window']==window]:
                packet=json.loads(Path(item['filepath']).read_text())
                for level,key in (('forecast','parent_forecast'),('realized_quota','parent_realized')):
                    pred=np.asarray(packet[key]);mid=.5*(pred+truth)
                    js=float(.5*(rel_entr(pred,mid).sum()+rel_entr(truth,mid).sum()))
                    for i,p in enumerate(PARENTS):
                        result.append(dict(window=window,variant=packet['variant'],level=level,parent=p,
                                           predicted=float(pred[i]),target=float(truth[i]),
                                           parent_abs_error=float(abs(pred[i]-truth[i])),TV=float(.5*np.abs(pred-truth).sum()),
                                           JS=js,target_mapped_mass=mapped,target_unknown_fraction=float(unknown/total),
                                           target_used=True,target_sha256=binding['sha256'],seal_sha256=core.sha(sealpath),
                                           evidence='DEVELOPMENT_POST_SEAL_COMPOSITION_ONLY_NO_INDEPENDENT_VALIDATION'))
            del x;core.official.cache_clear();gc.collect()
    core.table(OUT/'POST_SEAL_COMPOSITION_DIAGNOSTICS.csv',result)
    summary=[]
    for r in result:
        if r['parent']=='CM':summary.append({k:v for k,v in r.items() if k not in ('parent','predicted','target','parent_abs_error')})
    core.json_out(OUT/'POST_SEAL_SUMMARY.json',dict(status='EXECUTED_POST_SEAL',results=summary,target_used=True,
                  official_scores=None,independent_validation=False,conclusion='Diagnostic only; no model selection or promotion from these results.'))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('fit','evaluate'):raise SystemExit('run.py fit|evaluate')
    # Importing models creates tiny constants, so do so inside the shared lock.
    with core.numeric_lock():import composition.models
    fit() if sys.argv[1]=='fit' else evaluate()
