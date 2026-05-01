# Matching Networks Notebooks

Keep notebooks thin.

Each notebook should:

1. load a config
2. set the seed
3. build datasets, sampler, model, optimizer, and scheduler
4. call reusable training and evaluation helpers
5. log to MLflow
6. save plots and checkpoints as artifacts

Recommended naming:

- `omniglot_matchingnet_conv4.ipynb`
- `fc100_matchingnet_resnet12.ipynb`
- `cifarfs_matchingnet_resnet12.ipynb`
