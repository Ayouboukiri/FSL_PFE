# RelationNet

This directory contains the `Relation Network` few-shot classification experiments used in the project comparison suite.

## Paper Basis

The implementation is based primarily on the original paper:

- Flood Sung, Yongxin Yang, Li Zhang, Tao Xiang, Philip H. S. Torr, and Timothy M. Hospedales, `Learning to Compare: Relation Network for Few-Shot Learning`, CVPR 2018.
  Official paper: https://openaccess.thecvf.com/content_cvpr_2018/html/Sung_Learning_to_Compare_CVPR_2018_paper.html
  PDF: https://openaccess.thecvf.com/content_cvpr_2018/papers/Sung_Learning_to_Compare_CVPR_2018_paper.pdf

For broader positioning and fair-comparison context, the codebase also tracks these standard references:

- Oriol Vinyals et al., `Matching Networks for One Shot Learning`, NeurIPS 2016.
- Jake Snell et al., `Prototypical Networks for Few-Shot Learning`, NeurIPS 2017.
- Chelsea Finn et al., `Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks`, ICML 2017.
- Wei-Yu Chen et al., `A Closer Look at Few-shot Classification`, ICLR 2019.
- Yinbo Chen et al., `Meta-Baseline: Exploring Simple Meta-Learning for Few-Shot Learning`, ICCV 2021.

## Implementation Notes

The experiments in this repository keep the project-wide benchmarking protocol intact:

- same datasets: `Omniglot`, `FC100`, `CIFAR-FS`
- same backbone family: `Conv4`, `ResNet12`, `WRN`
- same episodic evaluation targets: `5-way 1-shot` and `5-way 5-shot`
- same checkpointing, MLflow, and email notification workflow as the other methods

The relation module follows the core paper idea:

- encode images into feature maps
- average support features class-wise to build class prototypes
- concatenate each query feature map with each class prototype map
- score relations with a learned relation module
- train using episodic supervision

## Files

- notebooks live in `architectures/`
- reusable implementation lives in [relationnet_impl.py](/workspace/new_system/methods/relationnet/relationnet_impl.py)
- notebook generator lives in [generate_relationnet_notebooks.py](/workspace/new_system/scripts/generate_relationnet_notebooks.py)
- single-run launcher lives in [run_relationnet_notebook.py](/workspace/new_system/scripts/run_relationnet_notebook.py)
- batch queue launcher lives in [run_relationnet_queue.py](/workspace/new_system/scripts/run_relationnet_queue.py)
