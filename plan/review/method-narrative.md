# Method narrative review — 2026-12-02
Reference consumed: local WFTNET.pdf, especially Framework and WFTBlock. Borrowed the exposition sequence (role, transformation, handoff), not its mechanisms or wording.

## Final structure
3.1: overlapping historical segments, position information, shared residual refinement, ordered contexts for retrieval.
3.2: differing horizon needs, context-plus-horizon query, reference-grid displacement, interpolation and relevance-weighted aggregation.
3.3: median and cumulative positive increments establish ordering; a shared historical projection adjusts predictions while preserving widths.
3.4: joint quantile objective connects representation learning and retrieval to prediction.

## Spec review
Task definition and all text before3.1 exactly unchanged. Seven equation blocks, four figure blocks, three tables and their values unchanged. Exact numeric architecture settings relocated to4.1 without altering results or training. No new external citation, figure, data, claim of denoising or calibration guarantee. WFTNET.pdf remains a local user-supplied reference and is not included in the commit.

## Technical/style review
Local patch/MLP/attention/head/correction code consulted. Independent read-only reviewer checked twice and passed final text: no cross-patch MLP or cross-variable modeling claim; uniform-grid offsets are not top-k; interpolation precedes attention; shared correction is applied to all quantiles. The seven quantiles are not called a full predicted distribution. K/V projection and normalized-history symbols are explicit.
Style script passed all prose checks. Scope comparison, equation/table/figure invariants, PDF text extraction and diff whitespace checks passed. PDF compiled with Tectonic and revised page visually inspected; final paper remains7 pages, portrait. No whole-paper six-page layout pass performed.
