# cifarfs

This dataset was organized automatically for few-shot learning experiments.

## Summary
- Handler: `cifar-fs`
- Original dataset path: `/workspace/data/cifarfs/cifar100`
- Created at (UTC): `2026-04-13T20:41:08.841564+00:00`
- Total normalized classes: `100`

## Splits
- `train`: 64 classes, 38400 images
- `val`: 16 classes, 9600 images
- `test`: 20 classes, 12000 images

## Notes
- Read train/val/test class membership from cifar100/splits/bertinetto/*.txt.
- Mapped cifar100/data/<class_name> folders into standardized split folders.
- Normalized class names independently within each split.
