"""Exact champion recipe; returns expression and source lineage without writing it."""
from common import *
def source(window):
    U=old.unit(window)
    U['baseline_rows']=core.canonical(U['baseline_rows'],U['ids'])
    U['quotas']=np.bincount(U['labels'][U['baseline_rows']],minlength=len(U['names']))
    return U
def emit(window,U,rows):
    rows=core.canonical(rows,U['ids']);m=old.read_model(window)
    pred,trace=v.emit(m,U['x'][rows],U['raw_labels'][rows],window=window)
    return pred,trace,rows
def verify(window,U,pred,rows):
    if window=='H4':
        import anndata as ad
        assert sha(CHAMP)==CHAMP_SHA
        back=ad.read_h5ad(CHAMP)
        np.testing.assert_array_equal(back.var_names.to_numpy(str),core.panel())
        matrix=back.X.toarray() if sparse.issparse(back.X) else np.asarray(back.X)
        assert digest(matrix)==MATRIX_SHA
        np.testing.assert_array_equal(pred,matrix)
        expected=load(V10/'champion/SOURCE_LINEAGE.npz')
        np.testing.assert_array_equal(rows,expected['rows'])
        assert np.array_equal(U['quotas'],expected['quotas'])
        return dict(status='EXACT_MATRIX_AND_H5AD_BYTES_VERIFIED',H5AD_SHA=CHAMP_SHA,matrix_SHA=MATRIX_SHA,
                    rows_SHA=digest(rows),gene_order_SHA=digest(core.panel()),receipt_SHA=sha(V10/'champion/RESULT.json'))
    a=load(V10/'experiments'/window/'BASE.npz')
    np.testing.assert_array_equal(rows,a['rows']);np.testing.assert_array_equal(pred,a['prediction'])
    return dict(status='EXACT_HISTORICAL_BASELINE',packet_SHA=sha(V10/'experiments'/window/'BASE.npz'),matrix_SHA=digest(pred))

