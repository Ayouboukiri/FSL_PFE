# FSL_PFE - Commandes d'execution

## 1) Aller dans le dossier
```bash
cd /workspace/FSL_PFE
```

## 2) Installer les dependances
```bash
pip install -r requirements.txt
pip install jupyter nbconvert
```

## 3) Lancer MLflow (optionnel)
```bash
cd /workspace/FSL_PFE
python -m mlflow server \
  --host 0.0.0.0 \
  --port 5010 \
  --backend-store-uri sqlite:////workspace/FSL_PFE/mlflow/mlflow.db \
  --default-artifact-root /workspace/FSL_PFE/mlflow/artifacts
```

## 4) Lancer le dashboard (optionnel)
```bash
cd /workspace/FSL_PFE
python dashboard/live_results_dashboard.py --host 0.0.0.0 --port 8080
```

## 5) Executer un notebook (mode manuel)
Exemple:
```bash
cd /workspace/FSL_PFE
jupyter nbconvert --to notebook --execute \
  methodes/matchingnet/architectures/omniglot_matchingnet_resnet12.ipynb \
  --output omniglot_matchingnet_resnet12.out.ipynb
```

## 6) Executer tous les notebooks d'une methode

### MatchingNet
```bash
cd /workspace/FSL_PFE
for nb in methodes/matchingnet/architectures/*.ipynb; do
  echo "Running $nb"
  jupyter nbconvert --to notebook --execute "$nb" --output "$(basename "${nb%.ipynb}").out.ipynb"
done
```

### ProtoNet
```bash
cd /workspace/FSL_PFE
for nb in methodes/protonet/architectures/*.ipynb; do
  echo "Running $nb"
  jupyter nbconvert --to notebook --execute "$nb" --output "$(basename "${nb%.ipynb}").out.ipynb"
done
```

### SiameseNet
```bash
cd /workspace/FSL_PFE
for nb in methodes/siameseNet/architectures/*.ipynb; do
  echo "Running $nb"
  jupyter nbconvert --to notebook --execute "$nb" --output "$(basename "${nb%.ipynb}").out.ipynb"
done
```

### RelationNet
```bash
cd /workspace/FSL_PFE
for nb in methodes/relationnet/architectures/*.ipynb; do
  echo "Running $nb"
  jupyter nbconvert --to notebook --execute "$nb" --output "$(basename "${nb%.ipynb}").out.ipynb"
done
```

## 7) Executer tous les notebooks (toutes methodes)
```bash
cd /workspace/FSL_PFE
for nb in methodes/*/architectures/*.ipynb; do
  echo "Running $nb"
  jupyter nbconvert --to notebook --execute "$nb" --output "$(basename "${nb%.ipynb}").out.ipynb"
done
```

## 8) Arreter MLflow et dashboard
```bash
pkill -f "mlflow server"
pkill -f "live_results_dashboard.py"
```
