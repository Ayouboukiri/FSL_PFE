# Live Results Dashboard

This dashboard scans `new_system/results` and builds paper-style comparison tables automatically.

It updates itself when:
- a new dataset appears
- a new method appears
- a new backbone appears
- a new run folder is added
- a running job updates its checkpoint metadata

## Start It

Run inside the container:

```bash
python /workspace/new_system/dashboard/live_results_dashboard.py --host 0.0.0.0 --port 8080
```

Then expose port `8080` from the container and open:

```text
http://localhost:8080
```

## What It Shows

- best completed run for each `dataset + method + backbone`
- `best_val_accuracy`
- `5-way 1-shot`
- `5-way 5-shot`
- active runs with:
  - current episode
  - total episodes
  - best validation accuracy so far

## Data Source

The dashboard reads the existing project outputs directly:

- `metrics.json`
- `config_used.yaml`
- `training_log.csv`
- `checkpoints/last_model.pt`

So you do not need to manually register new runs.
