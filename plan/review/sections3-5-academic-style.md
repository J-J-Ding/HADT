# Sections 3–5 academic prose review
Scope: targeted revision of the existing English ACM paper; abstract, Sections 1–2, tables, formulas, images, citations, and bibliography preserved.

## Findings and changes
| Location | Finding | Change |
|---|---|---|
| 3.1–3.3 | Long tensor-shape and broadcasting inventories interrupted the input-to-output explanation. | Keep input/output dimensions; explain query construction, sampled retrieval and ordered output in connected prose. |
| 3.2 | “Sparse attention” could suggest a separate module. | Describe attention over K sampled positions. |
| 3.3 | Ordering explanation and implementation details were repeated. | State positive increments, positive scaling and a common correction directly; preserve the ordering argument. |
| 3.4 | Parenthetical exclusions read like a defensive aside. | Explicitly scope the complexity statement to scoring/aggregation; separately state correction complexity. No end-to-end speed claim. |
| 4.1 | Dense parameter lists and repeated metric commentary. | Improve sentence flow; retain splits, seeds, selection, batch/variable policies, adapter input differences and aggregation rules. |
| 4.2 | Long-horizon drift, denoising and representation quality were asserted as causal explanations without dedicated evidence. | Report observed scores and exceptions directly; avoid generalization beyond the evaluated datasets. |
| 4.2 | Best-R2 examples were called representative. | Use illustrative examples and preserve the best-R2 selection rule and near-constant-window filtering. |
| 4.3 | A broad accuracy-benefit framing did not describe independent-head results at both horizons. | Distinguish guaranteed ordering from mixed, small accuracy differences; report existing H720 values. |
| 4.3 | A supplementary-material dependency remained despite the single-paper requirement. | Remove the reference; state the needed H720 observations in the main text. |
| 4.3 | Delta-MAE was defined without displayed corresponding results. | Keep the event-MAE definition used in the figure. |
| 4.4 | “Robust across a broad range” exceeded the limited sensitivity experiment. | State the tested K/a effects and their horizon dependence. |
| 5 | Repeated limitation wording crowded the short conclusion. | Retain the main result, ordering property, and one future-work sentence about coverage/dependencies. |

## Necessary qualifications retained
Coverage below nominal, lower independent-head H720 loss, no-RevIN/no-correction H720 results, differences in baseline head inputs and training variable use, and best-R2 example selection are scientific conditions, not defensive writing. No significance claim was added.

## Reviews
Spec review: pass. No equation/table/figure/citation/label changes; no pre-Method changes; no template/font or training changes. Existing single-file manuscript retained.
Quality review: pass. A read-only independent reviewer checked experimental conditions and interpretations twice. Its coverage-aggregation clarification was applied. Code was consulted for query sampling, head construction and shared correction.
Evidence: archived completion_ablation_aggregates.csv and no_revin_aggregates.csv, current Tables1–3, internal supplement.tex (not a required deliverable), local sampling/head/model implementations.
Checks: exact source comparisons for frozen objects; cross-reference validation; style_check.sh on prose-only extraction (no banned phrases, lists or unnecessary bold; one contiguous-paragraph notice manually reviewed); Tectonic compile; PDF extraction and page render inspection; git diff --check.
Remaining: whole-paper six-page layout was not part of this edit. Bibliographic authenticity was not re-audited; no new references introduced. Existing font/box warnings outside the revised prose and in unchanged formulas are not a claim of clean typesetting.
