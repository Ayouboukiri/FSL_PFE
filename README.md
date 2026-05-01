# FSL_PFE

Workspace autonome pour experiments Few-Shot Learning.

## Structure

- `methodes/`
  - `matchingnet/`
  - `protonet/`
  - `siameseNet/`
  - `relationnet/`
- `database/` (datasets locaux)
- `results/` (resultats locaux)
- `dashboard/` (interface de suivi)
- `mlflow/`
  - `mlflow.db`
  - `artifacts/`

Tout est organise dans ce dossier uniquement.

## Installation

```bash
cd /workspace/FSL_PFE
pip install -r requirements.txt
pip install jupyter nbconvert
```

## Lancer MLflow

```bash
cd /workspace/FSL_PFE
python -m mlflow server \
  --host 0.0.0.0 \
  --port 5010 \
  --backend-store-uri sqlite:////workspace/FSL_PFE/mlflow/mlflow.db \
  --default-artifact-root /workspace/FSL_PFE/mlflow/artifacts
```

## Lancer Dashboard

```bash
cd /workspace/FSL_PFE
python dashboard/live_results_dashboard.py --host 0.0.0.0 --port 8080
```

## Executer les methodes

### Option 1: Jupyter Notebook

```bash
cd /workspace/FSL_PFE
jupyter notebook
```

Ensuite ouvrir un notebook dans `methodes/*/architectures/` et faire Run All.

### Option 2: Terminal

```bash
cd /workspace/FSL_PFE
jupyter nbconvert --to notebook --execute \
  methodes/matchingnet/architectures/omniglot_matchingnet_resnet12.ipynb \
  --output omniglot_matchingnet_resnet12.out.ipynb
```

## Chemins internes a utiliser

- Datasets: `/workspace/FSL_PFE/database`
- Resultats: `/workspace/FSL_PFE/results`
- MLflow DB: `/workspace/FSL_PFE/mlflow/mlflow.db`
- MLflow Artifacts: `/workspace/FSL_PFE/mlflow/artifacts`

## Arreter les services

```bash
pkill -f "mlflow server"
pkill -f "live_results_dashboard.py"
```
