import numpy as np
from numpy.lib.utils import deprecate
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import os
from . import transforms
from PIL import Image, ImageFile
import torchvision


# Allow Pillow to read truncated JPEG images.
# This fixes errors like:
# OSError: image file is truncated (9 bytes not processed)
ImageFile.LOAD_TRUNCATED_IMAGES = True


class_list = [
    '_background_', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag',
    'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon',
    'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
    'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant',
    'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush'
]


def load_img_name_list(img_name_list_path):
    img_name_list = np.loadtxt(img_name_list_path, dtype=str)
    img_name_list = np.atleast_1d(img_name_list)
    return img_name_list


def load_cls_label_list(name_list_dir):
    return np.load(
        os.path.join(name_list_dir, 'cls_labels_onehot.npy'),
        allow_pickle=True
    ).item()


def robust_read_image(image_name):
    """
    Robust image reader for COCO JPEG images.

    Compared with imageio.imread, PIL + ImageFile.LOAD_TRUNCATED_IMAGES=True
    is more tolerant of slightly truncated JPEG files.
    """
    try:
        with Image.open(image_name) as img:
            img = img.convert("RGB")
            image = np.asarray(img).copy()

        return image

    except Exception as e:
        raise RuntimeError(
            "Failed to read image: {}. Original error: {}".format(
                image_name,
                repr(e)
            )
        )


class CocoDataset(Dataset):
    def __init__(
        self,
        root_dir=None,
        name_list_dir=None,
        split='train',
        stage='train',
    ):
        super().__init__()

        self.root_dir = root_dir
        self.stage = stage

        self.img_dir = os.path.join(root_dir, 'JPEGImages')
        self.label_dir = os.path.join(root_dir, 'SegmentationClass')

        self.name_list_dir = os.path.join(name_list_dir, split + '.txt')
        self.name_list = load_img_name_list(self.name_list_dir)

        # Expected directory format:
        #
        # COCO/
        # ├── JPEGImages/
        # │   ├── train2014/
        # │   └── val2014/
        # └── SegmentationClass/
        #     ├── train2014/
        #     └── val2014/
        if "train" in split:
            self.label_dir = os.path.join(self.label_dir, "train2014")
            self.img_dir = os.path.join(self.img_dir, "train2014")
        elif "val" in split:
            self.label_dir = os.path.join(self.label_dir, "val2014")
            self.img_dir = os.path.join(self.img_dir, "val2014")

    def __len__(self):
        return len(self.name_list)

    @staticmethod
    def _short_coco_name(img_full_name):
        """
        Convert:
            COCO_train2014_000000143733 -> 000000143733
            COCO_val2014_000000000042   -> 000000000042

        If the name is already short, return it unchanged.
        """
        if img_full_name.startswith("COCO_train2014_"):
            return img_full_name[len("COCO_train2014_"):]
        elif img_full_name.startswith("COCO_val2014_"):
            return img_full_name[len("COCO_val2014_"):]
        else:
            return img_full_name

    def _load_label(self, img_full_name):
        """
        Compatible with two mask filename formats:

        1. Full COCO style:
           COCO_train2014_000000143733.png

        2. Short numeric style:
           000000143733.png
        """
        short_img_name = self._short_coco_name(img_full_name)

        label_candidates = [
            os.path.join(self.label_dir, img_full_name + '.png'),
            os.path.join(self.label_dir, short_img_name + '.png'),
        ]

        for label_path in label_candidates:
            if os.path.exists(label_path):
                try:
                    with Image.open(label_path) as label_img:
                        label = np.asarray(label_img).copy()
                    return label
                except Exception as e:
                    raise RuntimeError(
                        "Failed to read label: {}. Original error: {}".format(
                            label_path,
                            repr(e)
                        )
                    )

        raise FileNotFoundError(
            "Cannot find COCO mask for {}. Tried: {}".format(
                img_full_name,
                label_candidates
            )
        )

    def __getitem__(self, idx):
        _img_name = self.name_list[idx]
        img_full_name = _img_name

        short_img_name = self._short_coco_name(img_full_name)

        # Compatible with full-name and short-name image formats.
        img_candidates = [
            os.path.join(self.img_dir, img_full_name + '.jpg'),
            os.path.join(self.img_dir, short_img_name + '.jpg'),
        ]

        img_path = None
        for candidate in img_candidates:
            if os.path.exists(candidate):
                img_path = candidate
                break

        if img_path is None:
            raise FileNotFoundError(
                "Cannot find COCO image for {}. Tried: {}".format(
                    img_full_name,
                    img_candidates
                )
            )

        image = robust_read_image(img_path)

        if self.stage == "train":
            label = self._load_label(img_full_name)
            _img_name = short_img_name

        elif self.stage == "val":
            label = self._load_label(img_full_name)
            _img_name = short_img_name

        elif self.stage == "test":
            label = image[:, :, 0]
            _img_name = short_img_name

        else:
            raise ValueError("Unsupported stage: {}".format(self.stage))

        return img_full_name, _img_name, image, label


class CocoClsDataset(CocoDataset):
    def __init__(
        self,
        root_dir=None,
        name_list_dir=None,
        split='train',
        stage='train',
        resize_range=[512, 640],
        rescale_range=[0.5, 2.0],
        crop_size=512,
        img_fliplr=True,
        ignore_index=255,
        num_classes=21,
        aug=False,
        **kwargs
    ):
        super().__init__(root_dir, name_list_dir, split, stage)

        self.aug = aug
        self.ignore_index = ignore_index
        self.resize_range = resize_range
        self.rescale_range = rescale_range
        self.crop_size = crop_size
        self.img_fliplr = img_fliplr
        self.num_classes = num_classes
        self.color_jittor = transforms.PhotoMetricDistortion()

        self.label_list = load_cls_label_list(name_list_dir=name_list_dir)

    def __len__(self):
        return len(self.name_list)

    def __transforms(self, image):
        img_box = None

        if self.aug:
            if self.rescale_range:
                image = transforms.random_scaling(
                    image,
                    scale_range=self.rescale_range
                )

            if self.img_fliplr:
                image = transforms.random_fliplr(image)

            if self.crop_size:
                image, img_box = transforms.random_crop(
                    image,
                    crop_size=self.crop_size,
                    mean_rgb=[0, 0, 0],
                    ignore_index=self.ignore_index
                )

        image = transforms.normalize_img(image)

        # HWC to CHW
        image = np.transpose(image, (2, 0, 1))

        return image, img_box

    @staticmethod
    def _to_onehot(label_mask, num_classes, ignore_index):
        _label = np.unique(label_mask).astype(np.int16)

        # exclude ignore index
        _label = _label[_label != ignore_index]

        # exclude background
        _label = _label[_label != 0]

        label_onehot = np.zeros(shape=(num_classes), dtype=np.uint8)
        label_onehot[_label] = 1

        return label_onehot

    def __getitem__(self, idx):
        img_full_name, img_name, image, _ = super().__getitem__(idx)

        image, img_box = self.__transforms(image=image)

        cls_label = self.label_list[img_full_name]

        if self.aug:
            return img_name, image, cls_label, img_box
        else:
            return img_name, image, cls_label


class CocoSegDataset(CocoDataset):
    def __init__(
        self,
        root_dir=None,
        name_list_dir=None,
        split='train',
        stage='train',
        resize_range=[512, 640],
        rescale_range=[0.5, 2.0],
        crop_size=512,
        img_fliplr=True,
        ignore_index=255,
        aug=False,
        **kwargs
    ):
        super().__init__(root_dir, name_list_dir, split, stage)

        self.aug = aug
        self.ignore_index = ignore_index
        self.resize_range = resize_range
        self.rescale_range = rescale_range
        self.crop_size = crop_size
        self.img_fliplr = img_fliplr
        self.color_jittor = transforms.PhotoMetricDistortion()

        self.label_list = load_cls_label_list(name_list_dir=name_list_dir)

    def __len__(self):
        return len(self.name_list)

    def __transforms(self, image, label):
        if self.aug:
            if self.img_fliplr:
                image, label = transforms.random_fliplr(image, label)

            image = self.color_jittor(image)

            if self.crop_size:
                image, label = transforms.random_crop(
                    image,
                    label,
                    crop_size=self.crop_size,
                    mean_rgb=[123.675, 116.28, 103.53],
                    ignore_index=self.ignore_index
                )

        image = transforms.normalize_img(image)

        # HWC to CHW
        image = np.transpose(image, (2, 0, 1))

        return image, label

    def __getitem__(self, idx):
        img_full_name, img_name, image, label = super().__getitem__(idx)

        image, label = self.__transforms(image=image, label=label)

        cls_label = self.label_list[img_full_name]

        return img_name, image, label, cls_label
