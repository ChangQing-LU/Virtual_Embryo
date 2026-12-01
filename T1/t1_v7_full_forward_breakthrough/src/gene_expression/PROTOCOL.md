# C: fixed-capacity all-gene direction experiment

All writes are confined to src/gene_expression and experiments/C_gene_expression.
Inputs are the FULL EARLY_MULTI_FORWARD frozen training statistics, filtered
before opening expression arrays to stage <= origin. H1/H3 use 8.5; H2 uses 9.5.
No evaluator, future official expression, hidden E12.5, installation or online call.

Two prespecified models: gene_context_ridge32 (within-study gene-delta residual
ridge with marker-program context and explicit horizon), and module4_residual32
(four training-only expression modules, horizon interactions, and shrunken
state-specific gene residual). Fixed alpha=32; rank=4; no parameter selection.
Frozen raw earlyhead, zero, past-linear, residual-time-shuffled, and gene-shuffled
controls are exported. All means/deltas are mean log1p(CP10K), not log fold change.
Missing measurement masks are retained; unsupported genes get zero delta.
Predictions are sealed before development validation. Validation uses strict
rolling prefixes and within-source contrasts, with train-only EXPR_HIGH,
PANEL2000 and fullgenes masks. It is development evidence; technical captures
and previously developed studies are not new biological replication.
Numerics use only the common V7 numeric.lock, BLAS1, 24GiB AS and 10GiB disk floor.
