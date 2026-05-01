# MatchingNet

Place notebook experiments in `architectures/` using the naming pattern `<dataset>_matchingnet_<backbone>.ipynb`.

Current direction:

- keep each notebook self-contained
- follow the same section structure as the ProtoNet notebooks
- keep one notebook per dataset and backbone
- change the config inside that notebook instead of creating schedule-specific duplicates
- use the same train, validation, and test protocol across methods when you want fair comparison
- save config snapshots, plots, checkpoints, and metrics from inside the notebook
- log to MLflow directly from the notebook code
