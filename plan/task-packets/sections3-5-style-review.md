# Task packet: Sections 3–5 academic prose review
Stage: S5 Review, targeted editing of existing text. Owner: controller; read-only independent experiment review: review_experiment_prose.
Scope: main.tex from Method through Conclusion. Do not edit pre-Method text, numerical table cells, formulas, images, bibliography, templates or training code.
Skills: using-research-writing, paper-orchestration, writing-core, writing-chapters (input-to-output flow), prompts-collection, peer-review, experiment-results-planning (existing real results only), verification.
Inputs: main.tex, local model/attention/head implementations, existing ablation aggregate CSV, supplement.tex as internal evidence only, figure-selection and export scripts.
Outputs: revised main.tex/main.pdf; review record and capability-use audit in plan/.
Reject: defensive prose or implementation inventories, unsupported causal/generalization/robustness claims, loss of experimental conditions, altered results, new supplement dependency, verbose RevIN explanation, new unrequested section structure.
Validation: source snapshot before change; unchanged prefix/tables/formulas/figures checks; evidence checks for numeric interpretations; style check on prose excerpt; Tectonic compilation; PDF text and page geometry; inspect edited page renders; git diff --check; selective commit and push.
No new data, plots, training, references, or mock data.
