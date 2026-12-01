"""Trainable P1-only state-mixture hurdle VAE, with frozen validation/test splits.

One known perturbation is learned. This is not an unseen-Gata4 predictor.
No P2 response, existing Gata4 candidate or official anchor is an input.
"""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
CP = ROOT / 'configs/research_v328_p1_trainable_generator_20261118.json'
C = json.loads(CP.read_text())
RUN, REPORT = ROOT / C['run'], ROOT / C['report']
torch.set_num_threads(2)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def put(p, x):
    with Path(p).open('x') as f:
        json.dump(x, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def npz(p, **x):
    with Path(p).open('xb') as f:
        np.savez_compressed(f, **x)


def load(p):
    with np.load(p, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def guard(allowed, output):
    allowed = {Path(p).resolve() for p in allowed}
    events = []
    def check(p, mode='r'):
        p = Path(os.fsdecode(p)).resolve()
        if isinstance(mode, str) and any(c in mode for c in 'wax'):
            return
        protected = (p.suffix in {'.npz', '.npy', '.h5ad', '.h5', '.pt', '.pth'}
                     or 'datasets/official' in str(p) or 'p2_replay' in str(p))
        if protected:
            if p not in allowed and output not in p.parents:
                raise PermissionError('V328 data allowlist: ' + str(p))
            events.append(str(p))
    def hook(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            if isinstance(args[2], int) and args[2] & (os.O_WRONLY | os.O_RDWR):
                return
            check(args[0], args[1])
    sys.addaudithook(hook)
    denied = []
    for p in [RUN/'test.npz', RUN/'validation.npz', Path(C['KO']),
              ROOT/'reports/research_v313_gata4_replay_20261116/context/T3_gata4/cohort.npz',
              Path('/forbidden/E8.75_ctnnb1_ko.h5ad')]:
        if p.resolve() in allowed:
            continue
        try:
            check(p)
        except PermissionError:
            denied.append(str(p))
        else:
            raise AssertionError('Forbidden read was not denied: '+str(p))
    return events, denied


def read_rows(path, rows, genes):
    a = ad.read_h5ad(path, backed='r')
    try:
        col = a.var_names.get_indexer(genes)
        assert (col >= 0).all()
        x = np.empty((len(rows), len(genes)), np.float32)
        for start in range(0, len(rows), 512):
            ids = rows[start:start+512]
            order = np.argsort(ids)
            z = a.X[ids[order], :][:, col]
            z = z.toarray() if sparse.issparse(z) else np.asarray(z)
            x[start:start+len(ids)] = z[np.argsort(order)]
        coord = np.asarray(a.obsm['spatial_3D'][rows], np.float32)
    finally:
        a.file.close()
    assert np.isfinite(x).all() and x.min() >= 0
    return x, coord


def prepare():
    RUN.mkdir(exist_ok=False)
    REPORT.mkdir(exist_ok=False)
    protocol = dict(config=C, utc=datetime.now(timezone.utc).isoformat(),
                    code_sha256=sha(__file__), config_sha256=sha(CP),
                    inputs={k: {'path': C[k], 'sha256': sha(C[k])} for k in ['WT','KO','panel']},
                    split='Separate deterministic permutations of WT and KO original row indices; 60/20/20. No stratification using KO labels. Existing published normalization is not refit.',
                    representation='PCA32 and 32 Kmeans states fitted only WT train, excluding Gata4/Gata5/Gata6/Mab21l2/Ctnnb1 from representation if present. KO train assigned by WT model; no author KO annotation.',
                    model='State-mixture conditional hurdle VAE: learned WT/KO state probabilities, encoder500+state+condition to latent16, decoder latent/state/condition to detection and positive expression. WT-state logit/positive-mean priors plus neural residual. Trainable final log-abundance calibration biases using ONLY KO train pseudobulk.',
                    loss='Detection BCE + positive Gaussian NLL + .02*latent KL (500-step warmup) + .1*composition CE. Every fourth step prior-sample mean MSE weighted4, using per-state expected positive values and Bernoulli probabilities, per-gene scale floor .1.',
                    controls=['WT train resampling','WT + source-trained mean calibration','KO train resampling: seen-target reference, not learned unseen-target prediction'],
                    selection=C['selection'],
                    target='P1 seen Mab21l2 internal source score 80–90; success not guaranteed or transferable to Gata4.',
                    freeze='Every checkpoint prediction, baseline and model hashed before validation; select by validation only; test read once after selection.',
                    anchors='Each split evaluator constructs its own WT floor and disjoint KO-half ceiling from that split; never Gata4 official anchors. All five public raw metrics and aggregation.',
                    caveat=C['boundary'], official_P2_P3_response_fit=False, API_calls=0, submissions=0)
    put(REPORT/'PROTOCOL_FROZEN.json', protocol)
    genes = Path(C['panel']).read_text().splitlines()
    splits = {k:{} for k in ['train','validation','test']}
    rows_manifest = {}
    for domain, name in enumerate(['WT','KO']):
        a = ad.read_h5ad(C[name], backed='r')
        n = a.n_obs
        a.file.close()
        ids = np.random.default_rng(C['split_seed']+domain).permutation(n)
        n0, n1 = int(n*.6), int(n*.2)
        pieces = [ids[:n0], ids[n0:n0+n1], ids[n0+n1:]]
        assert len(np.unique(np.concatenate(pieces))) == n
        rows_manifest[name] = {}
        for split, rows in zip(splits, pieces):
            x, coord = read_rows(C[name], rows, genes)
            splits[split].update({name+'_x':x, name+'_coord':coord, name+'_rows':rows})
            rows_manifest[name][split] = rows.tolist()
    records = {}
    for split, arrays in splits.items():
        p = RUN/(split+'.npz')
        npz(p, genes=np.array(genes), **arrays)
        records[split] = {'path':str(p), 'sha256':sha(p),
                          'WT_cells':len(arrays['WT_x']), 'KO_cells':len(arrays['KO_x'])}
    put(REPORT/'SPLITS.json', dict(records=records, rows=rows_manifest,
                                  preparer_read_all_P1_partitions=True,
                                  not_independent_animals=True))
    print('PREPARED', records, flush=True)


def fit_representation(d):
    w, k = d['WT_x'], d['KO_x']
    allowed = np.array([g not in {'Gata4','Gata5','Gata6','Mab21l2','Ctnnb1'} for g in d['genes']])
    ids = np.random.default_rng(C['split_seed']).choice(len(w), min(8192,len(w)), replace=False)
    pca = PCA(n_components=C['pca'], svd_solver='full', random_state=0).fit(w[ids][:,allowed])
    z = pca.transform(w[:,allowed])
    km = MiniBatchKMeans(n_clusters=C['clusters'], batch_size=1024, n_init=5,
                        random_state=C['split_seed']).fit(z)
    ws = km.predict(z)
    ks = km.predict(pca.transform(k[:,allowed]))
    prob, pos, sd = [], [], []
    global_pos = np.maximum((w.sum(0)/(w>0).sum(0).clip(1)), .5)
    for s in range(C['clusters']):
        a = w[ws==s]
        mask = a>0
        n = mask.sum(0)
        mu = np.divide(a.sum(0), n, out=global_pos.copy(), where=n>0)
        var = np.divide((a*a).sum(0), n.clip(1)) - mu*mu
        prob.append((n+.5)/(len(a)+1))
        pos.append(np.maximum(mu,.5))
        sd.append(np.sqrt(np.maximum(var,.25)))
    return dict(wstate=ws,kstate=ks,base_prob=np.array(prob,np.float32),
                base_pos=np.array(pos,np.float32), base_sd=np.array(sd,np.float32),
                allowed=allowed,pca_mean=pca.mean_,pca_components=pca.components_,centers=km.cluster_centers_)


class Generator(nn.Module):
    def __init__(self, representation):
        super().__init__()
        self.state = nn.Embedding(C['clusters'],16)
        self.condition = nn.Embedding(2,8)
        self.encoder = nn.Sequential(nn.Linear(524,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,2*C['latent']))
        self.decoder = nn.Sequential(nn.Linear(C['latent']+24,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,1000))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        p = representation['base_prob']
        self.register_buffer('base_logit',torch.tensor(np.log(p/(1-p))))
        self.register_buffer('base_pos',torch.tensor(representation['base_pos']))
        self.register_buffer('gene_scale',torch.tensor(np.maximum(representation['base_pos'].mean(0),1.)))
        self.log_sd = nn.Parameter(torch.tensor(np.log(representation['base_sd'].mean(0))).repeat(2,1))
        self.bias = nn.Parameter(torch.zeros(2,1000))
        counts = np.bincount(representation['wstate'],minlength=C['clusters'])+.5
        self.composition = nn.Parameter(torch.tensor(np.log(np.stack([counts,counts])/counts.sum()),dtype=torch.float32))

    def cond(self,s,c):
        return torch.cat([self.state(s),self.condition(c)],1)

    def decode(self,z,s,c):
        a = self.decoder(torch.cat([z,self.cond(s,c)],1))+self.bias[c]
        logits = (self.base_logit[s]+a[:,:500]).clamp(-14,14)
        value = (self.base_pos[s]+a[:,500:]).clamp(.05,12)
        sd = self.log_sd[c].clamp(-2,1.5).exp()
        return logits,value,sd

    def forward(self,x,s,c,stochastic=True):
        q = self.encoder(torch.cat([x/self.gene_scale,self.cond(s,c)],1))
        mu,lv = q[:,:C['latent']],q[:,C['latent']:].clamp(-8,8)
        z = mu+torch.randn_like(mu)*(.5*lv).exp() if stochastic else mu
        return (*self.decode(z,s,c),mu,lv)


def losses(model,x,s,c,step,tiny=False):
    lg,v,sd,mu,lv = model(x,s,c,stochastic=not tiny)
    mask = x>0
    bce = F.binary_cross_entropy_with_logits(lg,mask.float())
    positive = ((((v-x)/sd)**2*.5+sd.log())*mask).sum()/mask.sum().clamp_min(1)
    kl = -.5*(1+lv-mu.square()-lv.exp()).sum(1).mean()
    comp = F.cross_entropy(model.composition[c],s)
    total = bce+positive+(0 if tiny else C['kl_weight']*min(1,step/500))*kl+C['composition_weight']*comp
    return total,dict(bce=bce,positive_nll=positive,kl=kl,composition_ce=comp)


def export(p,x,coord,genes,method):
    a = ad.AnnData(x.astype(np.float32),obs=pd.DataFrame(index=[f'pred_{i:06d}' for i in range(len(x))]),
                   var=pd.DataFrame(index=genes))
    a.obsm['spatial_3D'] = coord.astype(np.float32)
    a.uns.update(method=method,prediction_target='Mab21l2_P1_internal',P2_candidate=False,
                 data_scope=C['boundary'])
    assert not p.exists()
    a.write_h5ad(p,compression='gzip')


def generate(model,seed,n,device):
    from scipy.special import ndtri
    # Fixed quasi-random generation, not rows copied from KO observations.
    u = torch.quasirandom.SobolEngine(1+C['latent']+1000,scramble=True,seed=seed).draw(n).numpy()
    prob = model.composition[1].softmax(0).detach().cpu().numpy()
    s = np.searchsorted(np.cumsum(prob),u[:,0]).clip(0,C['clusters']-1)
    z = ndtri(u[:,1:1+C['latent']].clip(1e-6,1-1e-6)).astype(np.float32)
    eps = ndtri(u[:,1+C['latent']+500:].clip(1e-6,1-1e-6)).astype(np.float32)
    gateu = u[:,1+C['latent']:1+C['latent']+500]
    with torch.no_grad():
        lg,v,sd = model.decode(torch.tensor(z,device=device),torch.tensor(s,device=device),torch.ones(n,dtype=torch.long,device=device))
        p = lg.sigmoid().cpu().numpy()
        value = np.clip(v.cpu().numpy()+sd.cpu().numpy()*eps,.01,12)
    x = ((gateu<p)*value).astype(np.float32)
    return x,dict(z=z,state=s,gate_u=gateu,positive_epsilon=eps,probability=prob)


def calibrate(x,target,device):
    xx = torch.tensor(x,dtype=torch.float32,device=device)
    tt = torch.tensor(target,dtype=torch.float32,device=device)
    gain = nn.Parameter(torch.zeros(500,device=device))
    opt = torch.optim.Adam([gain],lr=.04)
    loga = torch.where(xx>0,torch.log(torch.expm1(xx).clamp_min(1e-20)),torch.full_like(xx,-100.))
    trace = []
    for step in range(C['calibration_steps']+1):
        y = F.softplus(loga+gain[None,:])*(xx>0)
        loss = ((y.mean(0)-tt)**2).mean()
        if step%100==0:
            trace.append(dict(step=step,mse=float(loss.detach().cpu())))
        if step==C['calibration_steps']:
            break
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():gain.clamp_(-8,8)
    g = gain.detach().cpu().numpy()
    # One canonical emission formula is used by the actual H5AD.
    result = np.log1p(np.expm1(x.astype(float))*np.exp(g)).astype(np.float32)
    return result,g,trace


def train(seed,tiny=False):
    name = 'tiny' if tiny else f'seed{seed}'
    out = RUN/name
    out.mkdir(exist_ok=False)
    events,denied = guard([RUN/'train.npz'],out)
    d = load(RUN/'train.npz')
    rep = fit_representation(d)
    npz(out/'representation.npz',**rep)
    torch.manual_seed(seed);np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(C['device'])
    model = Generator(rep).to(device)
    x = np.concatenate([d['WT_x'],d['KO_x']])
    s = np.r_[rep['wstate'],rep['kstate']]
    c = np.r_[np.zeros(len(d['WT_x']),int),np.ones(len(d['KO_x']),int)]
    if tiny:
        ix = np.r_[np.arange(32),len(d['WT_x'])+np.arange(32)]
        x,s,c = x[ix],s[ix],c[ix]
    tx,ts,tc = torch.tensor(x,device=device),torch.tensor(s,dtype=torch.long,device=device),torch.tensor(c,dtype=torch.long,device=device)
    opt = torch.optim.AdamW(model.parameters(),lr=C['learning_rate'],weight_decay=1e-5)
    stop = 2000 if tiny else max(C['steps'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=stop,eta_min=C['final_learning_rate'])
    rng = np.random.default_rng(seed)
    probe = rng.choice(len(x),min(2048,len(x)),replace=False)
    target_mean = torch.tensor(np.stack([d['WT_x'].mean(0),d['KO_x'].mean(0)]),device=device)
    mean_scale = target_mean.square().mean().sqrt().clamp_min(.1)
    history,records = [],[]
    started = time.time()
    n = C['output_cells']
    carrier = np.random.default_rng(C['split_seed']+4).choice(len(d['WT_x']),n,replace=False)
    def monitor(step,grad=None):
        model.eval()
        with torch.no_grad():
            obj, parts = losses(model,tx[probe],ts[probe],tc[probe],step,tiny)
            lg,v,sd,mu,lv = model(tx[probe],ts[probe],tc[probe],stochastic=False)
            rec = dict(step=step,objective=float(obj.cpu()),gradient_norm=grad,
                       **{k:float(v.cpu()) for k,v in parts.items()},
                       deterministic_reconstruction_mse=float(((lg.sigmoid()*v-tx[probe])**2).mean().cpu()),
                       elapsed_seconds=time.time()-started)
        history.append(rec)
        print(name,'TRACE',json.dumps(rec),flush=True)
        model.train()
    monitor(0)
    for step in range(1,stop+1):
        ids = np.arange(len(x)) if tiny else rng.integers(len(x),size=C['batch'])
        opt.zero_grad()
        obj,parts = losses(model,tx[ids],ts[ids],tc[ids],step,tiny)
        if not tiny and step%4==0:
            dc = torch.arange(2,device=device).repeat_interleave(512)
            ds = torch.cat([torch.multinomial(model.composition[j].softmax(0).detach().cpu(),512,replacement=True) for j in range(2)]).to(device)
            lg,v,sd = model.decode(torch.randn(1024,C['latent'],device=device),ds,dc)
            means = torch.stack([(lg.sigmoid()*v)[dc==j].mean(0) for j in range(2)])
            obj = obj+C['mean_weight']*((means-target_mean)/mean_scale).square().mean()
        assert torch.isfinite(obj)
        obj.backward()
        gn = float(nn.utils.clip_grad_norm_(model.parameters(),20).detach().cpu())
        opt.step();schedule.step()
        if step%100==0:
            monitor(step,gn)
        if not tiny and step in C['steps']:
            model.eval()
            state = {k:v.detach().cpu().numpy() for k,v in model.state_dict().items()}
            ck = out/f'checkpoint_{step}.npz'
            npz(ck,**state)
            raw,latent = generate(model,seed+step,n,device)
            calibrated,gain,trace = calibrate(raw,d['KO_x'].mean(0),device)
            meta = out/f'generation_{step}.npz'
            npz(meta,**latent,gain=gain,raw=raw,calibrated=calibrated,carrier_rows=carrier)
            put(out/f'calibration_{step}.json',dict(trace=trace,unsupported_genes=np.flatnonzero((raw>0).sum(0)==0).tolist(),
                                                  maximum_mean_error=float(np.max(abs(calibrated.mean(0)-d['KO_x'].mean(0))))))
            for arm,y in [('raw',raw),('calibrated',calibrated)]:
                path=out/f'{arm}_{step}.h5ad'
                export(path,y,d['WT_coord'][carrier],d['genes'],f'P1_hurdle_CVAE_{arm}_{step}')
                records.append(dict(name=f'{name}_{arm}_{step}',seed=seed,arm=arm,step=step,
                                    path=str(path),sha256=sha(path),checkpoint_sha256=sha(ck),generation_sha256=sha(meta)))
            model.train()
    rec = dict(name=name,history=history,records=records,parameters=sum(p.numel() for p in model.parameters()),
               input_sha256=sha(RUN/'train.npz'),code_sha256=sha(__file__),
               seconds=time.time()-started,read_paths=sorted(set(events)),denied_tests=denied,
               tiny_reconstruction_ratio=history[-1]['deterministic_reconstruction_mse']/history[0]['deterministic_reconstruction_mse'] if tiny else None,
               fit_scope=C['boundary'])
    put(out/'FIT.json',rec)
    print(name,'COMPLETE',rec['seconds'],flush=True)


def baselines():
    out=RUN/'baselines';out.mkdir(exist_ok=False)
    events,denied=guard([RUN/'train.npz'],out)
    d=load(RUN/'train.npz');n=C['output_cells'];rng=np.random.default_rng(C['split_seed']+4)
    wi=rng.choice(len(d['WT_x']),n,replace=False);ki=rng.choice(len(d['KO_x']),n,replace=False)
    cal,g,trace=calibrate(d['WT_x'][wi],d['KO_x'].mean(0),torch.device(C['device']))
    npz(out/'mean_model.npz',gain=g,WT_rows=wi,KO_rows=ki)
    records=[]
    for name,x,coord in [('WT_copy',d['WT_x'][wi],d['WT_coord'][wi]),
                         ('WT_mean_calibrated',cal,d['WT_coord'][wi]),
                         ('KO_train_resample',d['KO_x'][ki],d['KO_coord'][ki])]:
        path=out/(name+'.h5ad');export(path,x,coord,d['genes'],name)
        records.append(dict(name=name,path=str(path),sha256=sha(path),arm='baseline',step=0))
    put(out/'FIT.json',dict(records=records,calibration_trace=trace,read_paths=sorted(set(events)),denied_tests=denied))


def freeze():
    records=[];models={}
    for name in ['baselines']+[f'seed{s}' for s in C['seeds']]:
        p=RUN/name/'FIT.json';fit=json.loads(p.read_text());records+=fit['records'];models[str(p)]=sha(p)
    put(REPORT/'PREDICTIONS_FROZEN.json',dict(records=records,model_manifests=models,
        protocol_sha256=sha(REPORT/'PROTOCOL_FROZEN.json'),code_sha256=sha(__file__),
        validation_opened=False,test_opened=False,P2_P3_response_opened=False))
    print('FROZEN',len(records),flush=True)


def evaluator_modules():
    peer=Path('/home/share/huadjyin/home/c-zhaochenyu/projects/JEAP_base/src')
    sys.path.insert(0,str(peer))
    from embryo_jepa.p2_replay import primary_metrics
    from embryo_jepa.p2_scoring import score
    return primary_metrics,score


def evaluate(stage):
    metric,aggregate=evaluator_modules()
    frozen=json.loads((REPORT/'PREDICTIONS_FROZEN.json').read_text())
    assert sha(__file__)==frozen['code_sha256']
    splits=['train','validation'] if stage=='validation' else ['test']
    if stage=='test':
        selected=json.loads((REPORT/'SELECTED.json').read_text())
        names=set(selected['neural_names'])|{'WT_copy','WT_mean_calibrated','KO_train_resample'}
        records=[r for r in frozen['records'] if r['name'] in names]
    else:records=frozen['records']
    rows=[];contexts={}
    for split in splits:
        d=load(RUN/(split+'.npz'))
        tx=d['KO_x'][:C['truth_cells']];cx=d['KO_x'][C['truth_cells']:2*C['truth_cells']]
        ref=d['WT_x'][:C['reference_cells']]
        zero_c=lambda x:np.zeros((len(x),3),np.float32)
        floor=metric('T3',ref,zero_c(ref),tx,zero_c(tx),ref,0)
        ceiling=metric('T3',cx,zero_c(cx),tx,zero_c(tx),ref,0)
        anchors={k:dict(floor=floor[k],ceiling=ceiling[k]) for k in floor}
        put(REPORT/(split+'_CONTEXT.json'),dict(floor=floor,ceiling=ceiling,anchors=anchors,
             split_sha256=sha(RUN/(split+'.npz')),truth_cells=len(tx),reference_cells=len(ref),
             own_source_anchors=True,Gata4_anchors_used=False))
        contexts[split]=anchors
        for r in records:
            assert sha(r['path'])==r['sha256']
            a=ad.read_h5ad(r['path']);x=np.asarray(a.X,np.float32)
            raw=metric('T3',x,np.asarray(a.obsm['spatial_3D']),tx,zero_c(tx),ref,0)
            result=aggregate(raw,anchors,'T3')
            row=dict(name=r['name'],split=split,raw=raw,**result,
                     mean_MSE=float(np.mean((x.mean(0)-tx.mean(0))**2)),
                     predicted_shape=list(x.shape),prediction_sha256=r['sha256'])
            rows.append(row);print('SCORE',json.dumps(row),flush=True)
    put(REPORT/(stage.upper()+'_RESULTS.json'),dict(rows=rows,scope=C['boundary']))
    if stage=='validation':
        validation=[r for r in rows if r['split']=='validation' and r['name'].startswith('seed')]
        winner=max(validation,key=lambda r:r['score'])
        # One selected checkpoint per seed also reports stochastic robustness.
        chosen=[max([r for r in validation if r['name'].startswith(f'seed{s}_')],key=lambda r:r['score']) for s in C['seeds']]
        put(REPORT/'SELECTED.json',dict(neural_names=[r['name'] for r in chosen],overall=winner['name'],
                                      validation_scores={r['name']:r['score'] for r in chosen},test_seen=False,
                                      rule=C['selection']))
    print(stage,'EVALUATION COMPLETE',len(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','train','tiny','baselines','freeze','validation','test'])
    parser.add_argument('--seed',type=int,default=C['seeds'][0]);a=parser.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='train':train(a.seed)
    elif a.stage=='tiny':train(a.seed,True)
    elif a.stage=='baselines':baselines()
    elif a.stage=='freeze':freeze()
    else:evaluate(a.stage)
