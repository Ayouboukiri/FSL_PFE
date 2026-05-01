# SiameseNet

Notebook experiments live in [architectures](/workspace/new_system/methods/siameseNet/architectures).

Naming pattern:

- `<dataset>_siameseNet_<backbone>.ipynb`

Current notebook set:

- Omniglot: `conv4`, `resnet12`, `wrn`
- FC100: `conv4`, `resnet12`, `wrn`
- CIFAR-FS: `conv4`, `resnet12`, `wrn`

The Siamese notebooks in this repo:

- train with episodic pairwise supervision
- validate on few-shot episodes
- save checkpoints, plots, logs, and metrics
- support MLflow logging
- work with `run_siamese_notebook.py` and `run_siamese_queue.py`
