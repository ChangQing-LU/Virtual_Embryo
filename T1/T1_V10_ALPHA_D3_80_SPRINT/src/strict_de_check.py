"""Historical DE-set definition check, scheduled separately by the controller.

Run: nicheflow/bin/python -B src/strict_de_check.py
Optional: --windows H2 --splits S1

Real work starts only inside common.lock(). No scoring or prediction is run.
Writes only evidence/STRICT_DE_DEFINITION_CHECK.csv and logs/strict_de_check.log.
Checksum/provenance metadata is embedded in CSV rows and the log, not sidecars.

Proof: with G=32285, if EVERY |float32 logmean delta|>=.25 gene has
p<=.05/G, each passes BH(.05) regardless of the other genes' p values.
All other genes are deleted by the effect floor even if significant. Exact
agreement with frozen up/dn therefore certifies the DE SET on this split.
Failure of this sufficient test means NOT_CERTIFIED, not BH failure.
This certifies neither full DES/calibration parity nor independent biology.
"""
import os
import sys
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
sys.dont_write_bytecode = True

import argparse
import contextlib
import csv
import datetime
import gc
import hashlib
import json
import resource
import traceback
from pathlib import Path

import common
import numpy as np
import scipy
from scipy import sparse
from scipy.stats import mannwhitneyu

EXPECTED_EVALUATOR = common.V7 / 'src/evaluation/__init__.py'
sys.path.insert(0, str(common.V7 / 'src'))
import evaluation
from t1exec.metric_snapshot import pseudobulk
import t1exec.metric_snapshot as metric_snapshot

GENES = 32285
ALPHA = .05
MIN_LFC = .25
MIN_CELLS = 10
BLOCK_GENES = 64
BONFERRONI = ALPHA / GENES
CSV_PATH = common.ROOT / 'evidence/STRICT_DE_DEFINITION_CHECK.csv'
LOG_PATH = common.ROOT / 'logs/strict_de_check.log'
WINDOWS = {
    'H1': (8.5, 9.5),
    'H2': (9.5, 10.5),
    'H3': (8.5, 10.5),
}
FIELDS = (
    'row_type', 'window', 'split', 'status', 'reason',
    'origin', 'target', 'origin_cells', 'target_cells', 'heldout_cells', 'genes',
    'cache_stats_SHA256', 'cache_seal_SHA256', 'ho_rows_SHA256',
    'source_origin_SHA256', 'source_target_SHA256', 'script_SHA256',
    'metadata_SHA256', 'metadata_json',
    'rm_float32_vs_cache_max_abs', 'rm_float32_vs_cache_L2',
    'rm_float32_vs_cache_exact', 'tm_float32_vs_cache_max_abs', 'tm_float32_vs_cache_L2',
    'cache_up_count', 'cache_down_count', 'actual_effect_up_count', 'actual_effect_down_count',
    'effect_up_exact', 'effect_down_exact', 'effect_sets_exact',
    'effect_up_missing_from_cache_json', 'effect_up_extra_in_cache_json',
    'effect_down_missing_from_cache_json', 'effect_down_extra_in_cache_json',
    'cache_up_down_reconstruct_from_cache_means_exact',
    'effect_genes_tested', 'bonferroni_threshold', 'all_effect_p_le_bonferroni',
    'effect_p_nonfinite_count', 'effect_p_max', 'effect_p_above_threshold_count',
    'effect_p_above_threshold_indices_json', 'actual_effect_delta_SHA256',
    'p_values_SHA256', 'gene_index', 'effect_direction', 'float32_mean_delta',
    'raw_p_value', 'passes_bonferroni', 'started_utc', 'finished_utc',
)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def encode_metadata(meta):
    text = canonical_json(meta)
    return text, hashlib.sha256(text.encode()).hexdigest()


def checked_official(stage):
    """Use admitted historical official loader; no H4/hidden target branch."""
    if stage not in (8.5, 9.5, 10.5):
        raise PermissionError('only legal official historical stages E8.5/E9.5/E10.5')
    x, _labels, _ids, binding = common.core.official(stage)
    if x.ndim != 2 or x.shape[1] != GENES or x.dtype != np.float32:
        raise ValueError('official matrix must be float32, panel-ordered, 32285 genes')
    values = x.data if sparse.issparse(x) else x
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('official matrix contains invalid expression')
    if binding.get('stage') != f'E{stage:.1f}':
        raise ValueError('official binding stage mismatch')
    return x, binding


def exact_float32_pseudobulk(x):
    """Match snapshot to_dense(X).mean(0), without regrouping row sums.

    Full-width dense float32 conversion is deliberate: chunked partial sums,
    sparse mean, or float64 accumulation could change .25 boundary membership.
    At most one full-width dense matrix is allocated here at a time. MWU uses
    only <=64-column blocks later. Refuse if the existing address-space budget
    cannot accommodate this conversion; do not substitute an approximation.
    """
    if x.dtype != np.float32:
        raise ValueError('pseudobulk input must already be float32')
    dense_bytes = int(x.shape[0]) * int(x.shape[1]) * np.dtype('f4').itemsize
    # Use current virtual size, not RSS, against the inherited RLIMIT_AS.
    virtual_bytes = int(Path('/proc/self/statm').read_text().split()[0]) * os.sysconf('SC_PAGE_SIZE')
    soft_limit, _ = resource.getrlimit(resource.RLIMIT_AS)
    if soft_limit != resource.RLIM_INFINITY and virtual_bytes + dense_bytes + (512 << 20) > soft_limit:
        raise MemoryError('exact dense float32 pseudobulk would exceed inherited address-space budget')
    common.guard()
    dense = x.toarray() if sparse.issparse(x) else np.asarray(x)
    try:
        mean = np.asarray(pseudobulk(dense)).ravel().copy()
        if mean.dtype != np.float32 or mean.shape != (GENES,) or not np.isfinite(mean).all():
            raise ValueError('unexpected float32 pseudobulk result')
        return mean
    finally:
        del dense
        gc.collect()


def valid_gene_set(a):
    original = np.asarray(a)
    if original.ndim != 1 or original.dtype.kind not in 'iu':
        raise ValueError('cache DE indices must be a 1D integer array')
    values = original.astype(np.int64)
    if np.any(values < 0) or np.any(values >= GENES) or len(np.unique(values)) != len(values):
        raise ValueError('cache DE indices invalid or repeated')
    return np.sort(values)


def checked_heldout(scorer, target_n):
    rows = np.asarray(scorer.stats['ho_rows'])
    if rows.ndim != 1 or rows.dtype.kind not in 'iu':
        raise ValueError('ho_rows must be a 1D integer array')
    rows = rows.astype(np.int64)
    if not len(rows) or len(np.unique(rows)) != len(rows) or np.any(rows < 0) or np.any(rows >= target_n):
        raise ValueError('invalid or duplicate heldout target indices')
    digest = array_sha(rows)
    if digest != scorer.meta['heldout_rows_sha256']:
        raise ValueError('ho_rows checksum differs from cache seal')
    if int(scorer.meta['n_target']) != target_n or int(scorer.meta['n_heldout']) != len(rows):
        raise ValueError('cache heldout/target population identity mismatch')
    # The frozen split builder puts n//2 in fit and the remainder in ho_rows.
    if len(rows) != target_n - target_n // 2:
        raise ValueError('ho_rows does not define the actual half-target population')
    return rows, digest


def dense_gene_block(x, indices):
    block = x[:, indices]
    return block.toarray() if sparse.issparse(block) else np.asarray(block)


def check_split(window, split, writer, base_meta):
    origin, target = WINDOWS[window]
    started = utc()
    summary = dict(row_type='SUMMARY', window=window, split=split, origin=origin, target=target,
                   genes=GENES, status='NOT_CERTIFIED', started_utc=started,
                   bonferroni_threshold=BONFERRONI, script_SHA256=base_meta['script_SHA256'])
    meta = dict(base_meta, window=window, split=split, origin=origin, target=target, started_utc=started)
    scorer = xo = xt = heldout = None
    print('START', window, split, started, flush=True)
    try:
        scorer = evaluation.load(window, split)
        if scorer.window != window or scorer.meta['split_label'] != split:
            raise ValueError('evaluation.load returned the wrong window/split')
        if float(scorer.meta['target']) != target:
            raise ValueError('cache target stage mismatch')
        summary.update(cache_stats_SHA256=scorer.meta['stats_verified_sha256'],
                       cache_seal_SHA256=scorer.meta['seal_verified_sha256'])
        meta.update(cache_stats_SHA256=summary['cache_stats_SHA256'],
                    cache_seal_SHA256=summary['cache_seal_SHA256'],
                    cache_meta=dict(scorer.meta))
        xo, bo = checked_official(origin)
        summary.update(origin_cells=int(xo.shape[0]), source_origin_SHA256=bo['sha256'])
        # Compute source actual mean before loading the other full population.
        ref_mean = exact_float32_pseudobulk(xo)
        xt, bt = checked_official(target)
        rows, rows_sha = checked_heldout(scorer, int(xt.shape[0]))
        summary.update(target_cells=int(xt.shape[0]), heldout_cells=int(len(rows)),
                       ho_rows_SHA256=rows_sha, source_target_SHA256=bt['sha256'])
        meta.update(source_origin_binding=bo, source_target_binding=bt,
                    origin_cells=summary['origin_cells'], target_cells=summary['target_cells'],
                    heldout_cells=summary['heldout_cells'], ho_rows_SHA256=rows_sha)
        heldout = xt[rows]
        target_mean = exact_float32_pseudobulk(heldout)
        rm_difference = ref_mean.astype(np.float64) - np.asarray(scorer.rm, dtype=np.float64)
        tm_difference = target_mean.astype(np.float64) - np.asarray(scorer.tm, dtype=np.float64)
        summary.update(rm_float32_vs_cache_max_abs=float(np.abs(rm_difference).max()),
                       rm_float32_vs_cache_L2=float(np.linalg.norm(rm_difference)),
                       rm_float32_vs_cache_exact=bool(np.array_equal(ref_mean, scorer.rm)),
                       tm_float32_vs_cache_max_abs=float(np.abs(tm_difference).max()),
                       tm_float32_vs_cache_L2=float(np.linalg.norm(tm_difference)))
        # Keep subtraction in float32, as in metric_snapshot.de_genes.
        delta = target_mean - ref_mean
        assert delta.dtype == np.float32
        actual_up = np.flatnonzero(delta >= MIN_LFC)
        actual_dn = np.flatnonzero(delta <= -MIN_LFC)
        effect = np.flatnonzero(np.abs(delta) >= MIN_LFC)
        cache_up, cache_dn = valid_gene_set(scorer.up), valid_gene_set(scorer.dn)
        if len(np.intersect1d(cache_up, cache_dn)):
            raise ValueError('cache up/down overlap')
        up_exact = bool(np.array_equal(actual_up, cache_up))
        dn_exact = bool(np.array_equal(actual_dn, cache_dn))
        cache_delta = scorer.tm - scorer.rm
        summary.update(
            cache_up_count=len(cache_up), cache_down_count=len(cache_dn),
            actual_effect_up_count=len(actual_up), actual_effect_down_count=len(actual_dn),
            effect_up_exact=up_exact, effect_down_exact=dn_exact, effect_sets_exact=up_exact and dn_exact,
            effect_up_missing_from_cache_json=canonical_json(np.setdiff1d(actual_up, cache_up).tolist()),
            effect_up_extra_in_cache_json=canonical_json(np.setdiff1d(cache_up, actual_up).tolist()),
            effect_down_missing_from_cache_json=canonical_json(np.setdiff1d(actual_dn, cache_dn).tolist()),
            effect_down_extra_in_cache_json=canonical_json(np.setdiff1d(cache_dn, actual_dn).tolist()),
            cache_up_down_reconstruct_from_cache_means_exact=bool(
                np.array_equal(cache_up, np.flatnonzero(cache_delta >= MIN_LFC)) and
                np.array_equal(cache_dn, np.flatnonzero(cache_delta <= -MIN_LFC))),
            actual_effect_delta_SHA256=array_sha(delta),
        )
        if min(xo.shape[0], len(rows)) < MIN_CELLS:
            raise ValueError('snapshot min_cells=10 condition not met; no sufficiency certificate')
        p_values = np.empty(len(effect), np.float64)
        for lo in range(0, len(effect), BLOCK_GENES):
            cols = effect[lo:lo+BLOCK_GENES]
            a = dense_gene_block(heldout, cols)
            b = dense_gene_block(xo, cols)
            # Match snapshot defaults: two-sided, method auto, continuity,
            # tie correction for asymptotic MWU; n>=10 avoids auto exact path.
            with np.errstate(all='ignore'):
                _statistic, block_p = mannwhitneyu(a, b, axis=0, alternative='two-sided')
            p_values[lo:lo+len(cols)] = np.asarray(block_p, dtype=np.float64)
            del a, b
            print('MWU_BLOCK', window, split, lo, len(cols), 'of', len(effect), flush=True)
        finite = np.isfinite(p_values)
        passes = finite & (p_values >= 0) & (p_values <= BONFERRONI)
        failed = effect[~passes]
        summary.update(effect_genes_tested=len(effect), all_effect_p_le_bonferroni=bool(passes.all()),
                       effect_p_nonfinite_count=int((~finite).sum()),
                       effect_p_max=float(p_values[finite].max()) if finite.any() else '',
                       effect_p_above_threshold_count=len(failed),
                       effect_p_above_threshold_indices_json=canonical_json(failed.tolist()),
                       p_values_SHA256=array_sha(p_values))
        reasons = []
        if not (up_exact and dn_exact):
            reasons.append('FLOAT32_EFFECT_SETS_DIFFER_FROM_FROZEN_CACHE')
        if not passes.all():
            reasons.append('BONFERRONI_SUFFICIENCY_NOT_PROVEN__NOT_A_BH_FAILURE_CLAIM')
        if reasons:
            summary.update(status='NOT_CERTIFIED', reason=';'.join(reasons))
        else:
            summary.update(status='CERTIFIED_DE_SET_EQUIVALENT', reason=(
                'EXACT_EMPTY_EFFECT_SET' if not len(effect) else
                'ALL_EFFECT_GENES_PASS_BONFERRONI_HENCE_BH_AND_MATCH_FROZEN_SETS'))
        meta.update(
            ref_float32_mean_SHA256=array_sha(ref_mean), target_half_float32_mean_SHA256=array_sha(target_mean),
            actual_effect_up_SHA256=array_sha(actual_up.astype(np.int64)),
            actual_effect_down_SHA256=array_sha(actual_dn.astype(np.int64)),
            cache_up_SHA256=array_sha(cache_up), cache_down_SHA256=array_sha(cache_dn),
            p_values_SHA256=summary['p_values_SHA256'], status=summary['status'], reason=summary['reason'],
        )
        summary['finished_utc'] = utc()
        meta['finished_utc'] = summary['finished_utc']
        meta_json, meta_sha = encode_metadata(meta)
        summary.update(metadata_json=meta_json, metadata_SHA256=meta_sha)
        writer.writerow(summary)
        for index, gene in enumerate(effect):
            writer.writerow(dict(
                row_type='EFFECT_GENE', window=window, split=split,
                origin=origin, target=target, status=summary['status'],
                metadata_SHA256=meta_sha, cache_stats_SHA256=summary['cache_stats_SHA256'],
                cache_seal_SHA256=summary['cache_seal_SHA256'], ho_rows_SHA256=rows_sha,
                gene_index=int(gene), effect_direction='up' if delta[gene] > 0 else 'down',
                float32_mean_delta=float(delta[gene]), raw_p_value=float(p_values[index]) if finite[index] else 'NONFINITE',
                passes_bonferroni=bool(passes[index]),
            ))
        print('SUMMARY', canonical_json({k: v for k, v in summary.items() if k != 'metadata_json'}), flush=True)
        return summary['status'] == 'CERTIFIED_DE_SET_EQUIVALENT'
    except Exception as exc:
        # A missing source, cache identity failure, memory refusal, or unproven
        # sufficient condition never silently becomes an equivalence claim.
        summary.update(status='NOT_CERTIFIED', reason=f'{type(exc).__name__}: {exc}', finished_utc=utc())
        meta.update(status=summary['status'], reason=summary['reason'], finished_utc=summary['finished_utc'])
        meta_json, meta_sha = encode_metadata(meta)
        summary.update(metadata_json=meta_json, metadata_SHA256=meta_sha)
        writer.writerow(summary)
        print('NOT_CERTIFIED', window, split, summary['reason'], flush=True)
        traceback.print_exc()
        return False
    finally:
        del scorer, xo, xt, heldout
        common.core.official.cache_clear()
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows', nargs='+', choices=tuple(WINDOWS), default=list(WINDOWS))
    parser.add_argument('--splits', nargs='+', choices=('S1', 'S2'), default=['S1', 'S2'])
    args = parser.parse_args()
    if len(set(args.windows)) != len(args.windows) or len(set(args.splits)) != len(args.splits):
        parser.error('duplicate window/split would duplicate evidence')
    if Path(evaluation.__file__).resolve() != EXPECTED_EVALUATOR.resolve():
        raise RuntimeError('wrong evaluation module loaded')
    # Immutable output: no retry overwrites a completed or failed evidence file.
    if CSV_PATH.exists() or LOG_PATH.exists():
        raise FileExistsError('strict DE CSV or log already exists; preserve previous evidence')
    base_meta = dict(
        schema='STRICT_DE_SET_BONFERRONI_SUFFICIENCY_V1', started_utc=utc(),
        script_SHA256=common.sha(Path(__file__)),
        evaluator_SHA256=common.sha(EXPECTED_EVALUATOR),
        evaluator_metric_core_SHA256=common.sha(EXPECTED_EVALUATOR.parent/'_metric_core.py'),
        evaluator_provenance_SHA256=common.sha(EXPECTED_EVALUATOR.parent/'provenance.json'),
        metric_snapshot_SHA256=common.sha(Path(metric_snapshot.__file__)),
        common_SHA256=common.sha(Path(common.__file__)),
        data_loader_SHA256=common.sha(common.Y/'t1_round1/t1v5/data/p3_distal_statistics.py'),
        python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
        genes=GENES, alpha=ALPHA, min_lfc=MIN_LFC, min_cells=MIN_CELLS,
        block_genes=BLOCK_GENES, bonferroni_threshold=BONFERRONI,
        mean_definition='snapshot pseudobulk on full-width dense float32; subtract in float32',
        MWU_definition='scipy.stats.mannwhitneyu(target_ho, origin, axis=0, alternative=two-sided); other arguments snapshot defaults',
        sufficiency='Every effect-gene p<=alpha/G implies BH inclusion regardless of other genes; non-effect genes are removed by effect threshold',
        limitations='DE sets only, NOT full DES/calibration parity or independent biological validation. No oracle/prediction/reverse-model computations.',
        windows=args.windows, splits=args.splits,
        official_calls=0, hidden_E12_5_reads=0,
    )
    # No data/caches are read, and no output file is created, before this lock.
    with common.lock():
        with LOG_PATH.open('x', buffering=1) as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                print('META', canonical_json(base_meta), flush=True)
                passed = 0
                with CSV_PATH.open('x', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDS)
                    writer.writeheader()
                    for window in args.windows:
                        for split in args.splits:
                            passed += int(check_split(window, split, writer, base_meta))
                            f.flush()
                print('CSV_SHA256', common.sha(CSV_PATH), flush=True)
                print('FINISHED', utc(), 'certified', passed, 'of', len(args.windows)*len(args.splits), flush=True)


if __name__ == '__main__':
    main()
