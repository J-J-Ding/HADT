# Boundary/calibration evidence and extension review
Date:2026-12-02.
Completed manuscript addition: one concise subsection and6-row table using pre-existing ETTh1 records. Grid results cover H96/720 boundary rates and pinball; calibration ACE/PICP90 explicitly cover H96. ACE decrease18.97% rounds to19.0%. Boundary population is3fixed test origins per seed, not full test. Independent review passed; defaults and interventions remain separate. Manuscript compiled and table visually inspected,7portrait pages.

New user-requested extension:7datasets×4horizons×3seeds×3settings=252fresh training jobs. This is planned/running infrastructure, not completed results. Same current constructor/seed yields identical initial weights for the paired settings; protocol records all config overrides. Historical records are not mixed with fresh controls in paired comparisons. Calibration lambda1 and temperature.1 fixed from prior validation selection; checkpoints chosen by validation pinball.

Driver reviewed independently. Implemented GPU UUID addressing and launch-time second GPU check. Idle threshold requires no compute processes, >=12GiB free, utilization<=10% twice. Existing processes are never terminated. Checkpoints resume via the existing driver; per-job locks prevent duplicate workers after controller restart.

Metrics helper passes4tests against original full-population evaluation, including actual HDA-NQ, uneven channel chunks, global scaler IDs, nonfinite and empty input. Driver passes3tests for identical initial states, actual tiny CPU train/checkpoint/restore/evaluation for all variants, and job locks. All7tests passed using the existing djjTF environment.

All raw outcomes and3-seed mean/sample SD are preserved in runs.csv and aggregates.csv. paired_comparisons.csv includes all matched metric comparisons; improved_metrics.csv selects favorable3-seed mean outcomes without rerunning seeds or retuning on test. This selection is an exploratory reporting aid, not proof that all settings/metrics improve.

Durable controller: outputs/boundary_calibration_extension_20261202. Initial status waiting_for_idle_gpu;0/252formal jobs completed at launch, because all GPUs were occupied by other compute tasks. CPU smoke tests are not counted as formal training. The progress.json and controller.log are authoritative for later status. No numerical outcome from the expanded matrix has been claimed.
