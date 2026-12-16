# DTP-CAL

Code for **DTP-CAL: CLIP-Based Dynamic Text Prototypes and Contextual Affinity Learning for Weakly Supervised Semantic Segmentation**.

## Environment

Linux, Python 3.8, and an NVIDIA GPU. Run commands from the project root.

```bash
conda create -n dtp-cal python=3.8 pydensecrf=1.0rc3 -c conda-forge -y
conda activate dtp-cal
python -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r requirements.txt
```

## Data

Prepare PASCAL VOC 2012 with augmented segmentation masks and MS COCO 2014 with semantic segmentation masks. Set `VOC_ROOT` and `COCO_ROOT` to their local directories.

```text
VOC2012/
  JPEGImages/
  SegmentationClassAug/
COCO/
  JPEGImages/{train2014,val2014}/
  SegmentationClass/{train2014,val2014}/
```

Split lists and image-level labels are in `datasets/voc/` and `datasets/coco/`. Attribute descriptions and embedding banks are in `attributes_text/`. CLIP ViT-B/16 weights are downloaded automatically or can be placed at `~/.cache/clip/ViT-B-16.pt`.

## Commands

```bash
export VOC_ROOT=/path/to/VOC2012
export COCO_ROOT=/path/to/COCO

bash run_train.sh voc
bash run_train.sh coco

VOC_CKPT=/path/to/voc/checkpoints/model_iter_30000.pth bash infer_seg_voc.sh
COCO_CKPT=/path/to/coco/checkpoints/model_iter_100000.pth bash infer_seg_coco.sh
VOC_CKPT=/path/to/voc/checkpoints/model_iter_30000.pth bash infer_lam.sh
```
