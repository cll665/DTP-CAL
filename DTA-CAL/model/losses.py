import torch
import torch.nn as nn


def get_seg_loss(pred, label, ignore_index=255):
    ce = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction='none')

    bg_label = label.clone()
    bg_label[label != 0] = ignore_index
    bg_sum = (bg_label != ignore_index).long().sum()
    bg_loss = ce(pred, bg_label.type(torch.long)).sum() / (bg_sum + 1e-6)

    fg_label = label.clone()
    fg_label[label == 0] = ignore_index
    fg_sum = (fg_label != ignore_index).long().sum()
    fg_loss = ce(pred, fg_label.type(torch.long)).sum() / (fg_sum + 1e-6)

    return (bg_loss + fg_loss) * 0.5


def get_aff_loss(inputs, targets, weights=None, ignore_index=255):
    raise NotImplementedError
