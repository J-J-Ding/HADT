# Boundary/calibration experiment services

The fixed study has252runs:7datasets ×4horizons ×3seeds ×default/interior-grid/calibration. Completed runs are retained. Model/training settings are frozen; scheduling changes affect resource admission only.

## Independent of chat and network

The main pipeline and auxiliary scheduler are local user-systemd services. They do not depend on an open terminal, SSH connection or this conversation. User lingering is enabled, so the user manager survives logout and starts at boot. Training uses local datasets and packages. Machine shutdown interrupts computation; saved checkpoints are reused after service restart.

Manuscript publication uses cached Tectonic dependencies by default (`TECTONIC_OFFLINE=1` behavior), tested with the current preview. GitHub push requires connectivity; a failed push exits the pipeline, and systemd retries after30seconds without rerunning completed training. The publisher reuses its already-compiled manuscript when result/source hashes are unchanged.

## Resources

User explicitly authorized sharing any GPU with sufficient free memory and multiple study tasks on a GPU. The main controller starts at most one worker per GPU; the auxiliary scheduler admits at most one additional worker, counting all active study processes including CUDA startup. The combined cap is2workers/GPU. Admission checks actual free memory twice and again before launch:12GiB for training,6GiB for evaluation-only runs already at their epoch cap. Batch size, model and epoch budgets are unchanged. Existing external tasks are not terminated.

## Progress

- `outputs/boundary_calibration_extension_20261202/progress.json`: main queue and overall completed count.
- `extra_progress.json`: main plus auxiliary study worker inventory.
- `pipeline.json`: training, publishing, committing, pushing or complete.
- `runs.csv` / `aggregates.csv`: all outcomes and complete3-seed mean/sample SD.
- `paired_comparisons.csv` / `improved_metrics.csv`: all paired metric comparisons and favorable means.
- `selection_audit.json`: exact selected manuscript examples and selection rule.

## Automatic paper update

Only after all252complete records and84three-seed groups pass artifact/config/initialization checks, the publisher updates the existing reference-grid/calibration subsection. It selects per-dataset interior-grid pinball improvements and calibration cases improving both ACE and pinball, explicitly labels them as selected comparisons, compiles in staging, backs up the old manuscript and checks concurrent edits before replacing main.tex/main.pdf. Other manuscript sections remain unchanged. The pipeline commits only those manuscript paths and pushes origin/main.

Preview generation is read-only with respect to the manuscript:

```bash
/home/dingjunjie/anaconda3/envs/djjTF/bin/python scripts/publish_boundary_calibration_extension.py
```

Service inspection:

```bash
systemctl --user status hda-boundary-calibration-20261202.service
systemctl --user status hda-boundary-calibration-extra-20261202.service
loginctl show-user dingjunjie -p Linger
```

Exact installed unit files are copied under `scripts/systemd/`.

## Half-hourly watchdog

`hda-boundary-calibration-monitor-20261202.timer` runs at00and30minutes of each hour in Asia/Shanghai. `Persistent=true` catches up after reboot; user lingering keeps the local manager alive independently of SSH/chat. An immediate first check is also run at installation.

The watchdog records exact completed counts, per-dataset counts, live study workers, GPU memory, service states and publication stage. It starts missing task services, while preserving slow but live training/evaluation. Reports are saved to `outputs/boundary_calibration_extension_20261202/monitor/latest.md`, `latest.json` and append-only `history.jsonl`. Errors are recorded locally. Once all252results and successful manuscript publication/push are confirmed, the timer disables itself.

```bash
systemctl --user list-timers hda-boundary-calibration-monitor-20261202.timer
```
