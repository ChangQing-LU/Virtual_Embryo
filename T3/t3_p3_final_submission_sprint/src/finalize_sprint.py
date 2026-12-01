"""Assemble local captain-review package. Never contacts a competition API."""
import datetime,json,csv,hashlib,shutil,platform
from pathlib import Path
import numpy as np
import scipy
ROOT=Path(__file__).resolve().parents[1];HOME=ROOT.parents[1]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return list(csv.DictReader(p.open()))
def dump(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def write(p,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
safe=ROOT/'predictions/FINAL_SAFE_CANDIDATE.h5ad';expected='5330f85b24e5f61f5880a967c78a3dfe935443a9f69dac610f52415e421b9687'
assert sha(safe)==expected
assert not (ROOT/'predictions/FINAL_RESEARCH_CANDIDATE.h5ad').exists()
audit=json.loads((ROOT/'agents/safe/REBUILD_SAFE_AUDIT.json').read_text());assert audit['status']=='PASS'
red=json.loads((ROOT/'agents/last_redteam/LAST_EXPERIMENT_INDEPENDENT_AUDIT.json').read_text())
gate=json.loads((ROOT/'diagnostics/LAST_EXPERIMENT_GATE.json').read_text());assert gate['status']=='NO_GO_RETAIN_SAFE_B1'
boundary=json.loads((ROOT/'configs/SPRINT_BOUNDARY.json').read_text());now=datetime.datetime.now(datetime.timezone.utc)
deadline=datetime.datetime(2026,11,26,11,59,0,tzinfo=datetime.timezone.utc)
closed=dict(status='RESEARCH_CLOSED_SAFE_BASELINE_ONLY',at=now.isoformat(),reason='one frozen route failed source gate; no more fits, H5AD generation or developer-score selection',seconds_since_start=(now-datetime.datetime.fromisoformat(boundary['started_utc'])).total_seconds(),deadline_utc_conservative=deadline.isoformat(),research_mandatory_stop_utc=(deadline-datetime.timedelta(hours=24)).isoformat(),seconds_remaining=(deadline-now).total_seconds())
dump(ROOT/'diagnostics/RESEARCH_CLOSED.json',closed)
for name in ['checkpoint_6000.npz','representation.npz']:
 origin=HOME/'arginine/ctrltrans/runs/research_v328_p1_trainable_generator_20261118/seed3281811'/name
 dest=ROOT/'checkpoints'/('B1_'+name)
 if not dest.exists():shutil.copyfile(origin,dest)
 assert sha(origin)==sha(dest)
panel=HOME/'datasets/official/p3_20261028/panels/T3__bcatenin.genes.txt'
shutil.copyfile(panel,ROOT/'configs/T3__bcatenin.genes.txt')
shutil.copyfile(ROOT/'agents/compliance/SOURCE_COMPLIANCE.md',ROOT/'SOURCE_COMPLIANCE.md')
shutil.copyfile(ROOT/'agents/compliance/TEAM_CHECKLIST.md',ROOT/'TEAM_SUBMISSION_CHECKLIST.md')
with (ROOT/'TEAM_SUBMISSION_CHECKLIST.md').open('a') as f:f.write("""

## Concrete file awaiting captain decision

Board T3:bcatenin; stage E8.75; null-response Ctnnb1 fallback B1.
Path predictions/FINAL_SAFE_CANDIDATE.h5ad; 3000x500; 921381 bytes.
SHA256 5330f85b24e5f61f5880a967c78a3dfe935443a9f69dac610f52415e421b9687.
This sprint independently rebuilt expression/coordinates bitwise and ran the
official local loader with the freshly reconfirmed public contract. No server
format acceptance or scored submission is claimed.

Captain must confirm today's team/captain, Human/Agent track and required
authentic evidence, current per-board quota/history, no concurrent teammate
upload, data entitlement/Terms, exact board+SHA approval, then designate the
authorized uploader. No new opt-in is necessary to prepare this WT/P1-only
file. Do not infer opt-in from the historical validation lock.

Local readiness is READY_FOR_TEAM_APPROVAL / SAFE_BASELINE_ONLY. Formal
eligibility remains UNVERIFIED until those checks. No automatic official
operation, second candidate or second attempt is authorized by this package.
""")
rows=read(ROOT/'agents/eligibility/P3_CANDIDATE_ELIGIBILITY.csv')
ref=next(r for r in rows if r['candidate']=='B1_V330_WT_decoder').copy()
ref.update(candidate='FINAL_SAFE_CANDIDATE',path=str(safe),sha256=expected,
 content_reason='Exact frozen B1 binary; new independent expression/coordinate reconstruction and official local format PASS; current team unknown',
 evidence=str(ROOT/'FINAL_SAFE_CANDIDATE.json'))
rows.append(ref);write(ROOT/'P3_CANDIDATE_ELIGIBILITY.csv',rows)
shutil.copyfile(ROOT/'agents/eligibility/LATEST_INHERITED_FOUR_SCORES.csv',ROOT/'diagnostics/INHERITED_LOCAL_TOTALS.csv')
shutil.copyfile(ROOT/'agents/eligibility/LATEST_INHERITED_FIVE_AXIS.csv',ROOT/'diagnostics/INHERITED_LOCAL_FIVE_AXIS.csv')
scores=read(ROOT/'LAST_EXPERIMENT_RESULTS.csv')
fit=json.loads((ROOT/'diagnostics/LAST_FIT_FROZEN.json').read_text())
with (ROOT/'diagnostics/FINAL_EXPERIMENT_DELTAS.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['seed','domain','baseline_CRPS','main_CRPS','delta_lower_is_better','relative_delta','mean_bias_MSE_delta']);w.writeheader()
 deltas=[]
 for seed in [3281811,3281812]:
  for domain in ['P1_WT_validation','E8.75_official_WT_query']:
   b=next(r for r in scores if int(r['seed'])==seed and r['domain']==domain and r['arm']=='B1_clipped')
   a=next(r for r in scores if int(r['seed'])==seed and r['domain']==domain and r['arm']=='main_truncated')
   delta=float(a['hurdle_CRPS'])-float(b['hurdle_CRPS'])
   d=dict(seed=seed,domain=domain,baseline_CRPS=float(b['hurdle_CRPS']),main_CRPS=float(a['hurdle_CRPS']),delta_lower_is_better=delta,relative_delta=delta/float(b['hurdle_CRPS']),mean_bias_MSE_delta=float(a['marginal_mean_MSE'])-float(b['marginal_mean_MSE']))
   w.writerow(d);deltas.append(d)
report="""# READY_FOR_TEAM_APPROVAL — SAFE_BASELINE_ONLY

**正式上传尚未执行；当前团队/track/额度与具体SHA授权未核实。**

## 1. 可交付件

predictions/FINAL_SAFE_CANDIDATE.h5ad，B1 V330 WT decoder，3000×500，
921381字节。SHA256：
5330f85b24e5f61f5880a967c78a3dfe935443a9f69dac610f52415e421b9687

二进制复用原B1，无metadata重写。独立进程按白名单WT推理缓存与P1
checkpoint重建表达/坐标，均位级一致；官方本地loader、500panel顺序、
float32、finite、非负、spatial_3D、1000–7449细胞合同均PASS。
这是有明确Ctnnb1 board配置的**零响应保底**，不是学会Ctnnb1效应的模型。
缓存重放不冒充从裸checkpoint重建全部历史推理/载体选择；历史训练commit
未记录的部分仍UNKNOWN，不能用今日Git HEAD代替。

## 2. 最新共享成果及资格

动态核查已到V459：只archive metadata；V458下载未完成，V456来源门失败。
保留开发件V444 two_day：seed3281811 KO2/KO1
69.434613497/65.835856965；seed3281812为69.308753679/65.435908069。
这些四分及各轴raw/skill/贡献**继承冻结JSON，本轮未新评分**。
V438已完成但来源和开发门失败。V422/V427/V438/V444均为GATA4专属响应/
组成链，无经验证Ctnnb1推理接口，不改名迁移。B1是现有证据最完整的
checkpoint型保底选择；没有证据证明它的隐藏Ctnnb1表现优于B0。
距75仍有5.565387个Gata4开发分，仅为算术差，不是P3预测。

## 3. 最后唯一实验与止损

仅测试WT正值发射“裁剪Gaussian→截断Gaussian”，每seed只从2048个P1 WT
训练细胞MLE拟合一个scale：0.976817064、0.975811466，各13次目标计算。
拟合0.99秒，评估44.18秒，单CPU线程，峰值内存约206MB，无GPU。
冻结后一次性评估512个P1 WT验证细胞及768个E8.75 WT query细胞；
主模型、同scale裁剪消融、错配sigma负对照、train-only state empirical均保留。

|seed|域|B1 CRPS|新模型CRPS|
|---|---|---:|---:|
|3281811|P1 WT|0.226440764|0.226450471|
|3281811|E8.75 WT|0.317161297|0.317226396|
|3281812|P1 WT|0.226180777|0.226191495|
|3281812|E8.75 WT|0.316235813|0.316305040|

越低越好，四处均未改善，未达预声明1%增益门槛。截断与同scale裁剪
几乎相同，说明该边界处理不是真正瓶颈。独立红队复核CRPS误差
≤2.78e-17、WT前馈相对canonical缓存最大误差1.91e-6；
数值正确不代表预测获益。**结束研发，不创建研究H5AD、不继续调参。**
旧K562失败模型未扩训，未重扫原始计数，也未读取P2/隐藏Ctnnb1表达。
P1验证/teacher历史已被使用；本次WT重构不称未知靶点或独立研究验证。

## 4. 证据边界与队长动作

TRANSFER_NOT_ESTABLISHED；研究候选NO_GO；保底内容ELIGIBLE，
团队和正式提交状态UNVERIFIED。B1相对匹配WT：均值0.437531 vs0.494433，
零比例0.911502 vs0.895512，协方差相对Frobenius差0.659894；
完整逐基因/状态参考已交付，不能将这些差异解释为Ctnnb1因果响应。
B2表达/坐标等价B1，不占第二次机会。

官方公开deadline已重新确认：2026-11-26 19:59北京；研发最迟11-25 19:59停止，
本轮已提前停止。历史11月14日快照证明团队狗熊哆嗦毛T3曾用1/2次，
v15历史得分50.5302；不能推断当前剩1次或B1已提交。
当前team/captain、Human/Agent track、P2授权、剩余额度、同队并发提交、
exact-SHA批准与Agent真实锁定轨迹仍需队长核实。无需为本WT保底擅自opt-in；
不得将人类指导历史包装成自主Agent轨迹。队长确认并授权上传后，保留真实
submission/board/SHA/time/receipt/track记录；本轮0API/opt-in/上传/正式计分。

复现命令见REPRODUCE.md；权重/来源/SHA见FINAL_SAFE_CANDIDATE.json与MANIFEST.json。
"""
(ROOT/'FINAL_STATUS.md').write_text(report.replace('\n+','\n'))
(ROOT/'FINAL_DECISION.md').write_text("""# READY_FOR_TEAM_APPROVAL

Technical decision: SAFE_BASELINE_ONLY. Research decision: NO_GO.

Approve only the concrete FINAL_SAFE_CANDIDATE.h5ad SHA
5330f85b24e5f61f5880a967c78a3dfe935443a9f69dac610f52415e421b9687,
board T3:bcatenin, if current captain/team/track/quota/evidence and Terms checks
are satisfied. This is a frozen WT/null-response fallback; hidden Ctnnb1
accuracy and improvement over WT are unknown. No research H5AD is promoted.

P0 formal team eligibility is still UNVERIFIED. FILE_READY and
FORMAT_VALIDATED are true; OFFICIALLY_SUBMITTED and OFFICIALLY_ACCEPTED are
false for this sprint. Historical other submissions are recorded separately.
No opt-in/upload/score call is performed. See TEAM_SUBMISSION_CHECKLIST.md.
""".replace('\n+','\n'))
(ROOT/'REPRODUCE.md').write_text("""# Local reproduction and scope

Run in this independent project with existing NumPy/SciPy/anndata environment.
No GPU, no remote endpoint, no official attempt consumed.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    python src/rebuild_safe.py
    python src/compare_safe_candidates.py

rebuild_safe.py is the actual independently executed cache-replay and local
official-format command. It preserves the original B1 binary SHA. Checkpoint
and representation copies are checkpoints/B1_checkpoint_6000.npz and
checkpoints/B1_representation.npz; original paths and complete input SHAs are
in FINAL_SAFE_CANDIDATE.json. This is not historical raw-checkpoint full
pipeline retraining. The original B1 is never overwritten.

The one final experiment was actually executed sequentially:

    python src/last_emission_experiment.py freeze
    python src/last_emission_experiment.py fit
    python src/last_emission_experiment.py evaluate

Frozen paths deliberately reject overwrites. Use a fresh directory under
the same projects/ depth, preserving src/ and empty subdirectories, to rerun.
All numerical source accesses are explicit archive members; no KO_x,
P2 truth, hidden Ctnnb1 or historical parent expression is requested.
P1-trained shared WT/Mab weights are legal inherited training weights, not
a claim the teacher never saw official training KO. No candidate generated
because the fixed source gate failed.

Independent scientific and safe-file verification:

    python agents/last_redteam/audit_last_emission.py
    python src/finalize_sprint.py

The redteam records a preserved float32 tolerance-only audit failure and
correction; no main code, model, threshold or result was changed. Main CRPS
uses64 equally spaced quantile nodes (discrete approximation); independently
verified with the equivalent expected-absolute-distance formula. Column
boundary_lower_expected is fraction of forecast MEANS below .011, not
the probability mass exactly at the lower bound; not a promotion metric.

Existing V422/V427/V438/V444 scores are inherited, not rerun. Current P2
authorization is unknown, so no new Gata4 five-axis scoring was attempted.
No official submission script is provided because exact-SHA team approval,
track and current quota remain unknown. Captain checklist and unchanged
public rules/data/terms snapshots are in agents/compliance/.
""".replace('\n+','\n'))
dump(ROOT/'diagnostics/LOCAL_READY_RECEIPT.json',dict(status='READY_FOR_TEAM_APPROVAL',technical='SAFE_BASELINE_ONLY',
 file_sha256=expected,FILE_READY=True,FORMAT_VALIDATED=True,content_eligibility='ELIGIBLE',
 team_eligibility='UNVERIFIED',research_candidate='NO_GO',TRANSFER='TRANSFER_NOT_ESTABLISHED',
 OFFICIALLY_SUBMITTED=False,OFFICIALLY_ACCEPTED=False,competition_API_calls=0,uploads=0,opt_in=0,
 python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__))
dump(ROOT/'diagnostics/STAGE_TIMING.json',dict(started_utc=boundary['started_utc'],assembled_utc=now.isoformat(),
 elapsed_minutes=closed['seconds_since_start']/60,parallel_execution=True,
 A_eligibility_artifact_mtime_utc=datetime.datetime.fromtimestamp((ROOT/'agents/eligibility/P3_CANDIDATE_ELIGIBILITY.csv').stat().st_mtime,datetime.timezone.utc).isoformat(),
 B_safe_audit_mtime_utc=datetime.datetime.fromtimestamp((ROOT/'agents/safe/REBUILD_SAFE_AUDIT.json').stat().st_mtime,datetime.timezone.utc).isoformat(),
 C_experiment_wall_seconds=45.16123723983765,D_redteam_completed=True,budgets_minutes=boundary['stage_budgets_minutes'],
 annotation='Stages overlapped by explicit user-authorized agent work; mtime is artifact completion observation, not inferred phase start.'))
print('ASSEMBLED',closed['status'],'elapsed_minutes',closed['seconds_since_start']/60,flush=True)
