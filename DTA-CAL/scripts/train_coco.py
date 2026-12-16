import argparse
import datetime
import logging
import os
import random
import sys
sys.path.append("./")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import coco
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel
from utils.pyutils import AverageMeter, cal_eta, setup_logger
from utils.tbutils import make_grid_image, make_grid_label
from engine import build_network, build_optimizer, build_validation
from utils.affutils import refine_cams_with_aff, refine_cams_with_bkg_weclip
from model.losses import get_seg_loss, get_aff_loss
from utils.camutils import (
    get_mask_by_radius,
    lam_to_label,
    cure_attr_map,
    get_text_confidence,
    get_seg_confidence,
    fuse_confidence_maps,
    build_static_affinity_target_with_conf,
    build_agreement_affinity_target,
)
from utils import imutils
from utils.PAR import PAR
from torch.utils.tensorboard import SummaryWriter

import warnings
warnings.filterwarnings('ignore')

parser = argparse.ArgumentParser()

##### Parameter settings
parser.add_argument("--model", default="ExCEL_ViT-B/16", type=str, help="custom clip")
parser.add_argument("--dataset_name", default="ms_coco", type=str, help="custom clip")
parser.add_argument("--attr_json", default="./attributes_text/descriptors_ms_coco_gpt4.0_cluster_a_photo_of4.json", type=str, help="custom clip")
parser.add_argument("--num_attri", default=224, type=int, help="number of attribution tokens")
parser.add_argument("--embedding_dim", default=256, type=int, help="number of attribution tokens")
parser.add_argument("--in_channels", default=768, type=int, help="number of attribution tokens")
parser.add_argument("--radius", default=8, type=int, help="affinity mask radius")

### loss weight
parser.add_argument("--w_seg", default=1.0, type=float, help="w_seg")
parser.add_argument("--w_diver", default=0.1, type=float, help="w_diver")

### CAPAD / agreement params
parser.add_argument("--conf_text_w", default=0.6, type=float, help="weight of text confidence")
parser.add_argument("--conf_seg_w", default=0.4, type=float, help="weight of segmentation confidence")
parser.add_argument("--conf_w_min", default=0.2, type=float, help="minimum pair weight")
parser.add_argument("--static_pair_conf_thre", default=0.0, type=float, help="pair confidence threshold in static stage")
parser.add_argument("--agree_pair_conf_thre", default=0.55, type=float, help="pair confidence threshold in agreement stage")
parser.add_argument("--seg_pair_conf_thre", default=0.70, type=float, help="segmentation confidence threshold in agreement stage")
parser.add_argument("--agreement_start", default=60000, type=int, help="iteration to start agreement-based affinity filtering")

### training utils
parser.add_argument("--max_iters", default=100000, type=int, help="max training iters")
parser.add_argument("--log_iters", default=200, type=int, help="logging iters")
parser.add_argument("--eval_iters", default=100, type=int, help="validation iters")
parser.add_argument("--warmup_iters", default=200, type=int, help="warmup_iters")

### cam utils
parser.add_argument("--high_thre", default=0.7, type=float, help="high_bkg_score")
parser.add_argument("--low_thre", default=0.25, type=float, help="low_bkg_score")
parser.add_argument("--bkg_thre", default=0.5, type=float, help="bkg_score")
parser.add_argument("--cam_scales", default=(1.0, 0.5, 0.75, 1.5), help="multi_scales for cam")
parser.add_argument("--ignore_index", default=255, type=int, help="ignore index")
parser.add_argument("--pooling", default='gmp', type=str, help="pooling choice for patch tokens")

### log utils
parser.add_argument("--pretrained", default=True, type=bool, help="use imagenet pretrained weights")
parser.add_argument("--save_ckpt", default=True, action="store_true", help="save_ckpt")
parser.add_argument("--tensorboard", default=False, type=bool, help="log tb")
parser.add_argument("--seed", default=0, type=int, help="fix random seed")
parser.add_argument("--work_dir", default="./outputs", type=str, help="w_outputs")
parser.add_argument("--log_tag", default="train_coco", type=str, help="train_coco")

### dataset utils
parser.add_argument("--data_folder", default='./data/COCO/', type=str, help="dataset folder")
parser.add_argument("--list_folder", default='datasets/coco', type=str, help="train/val/test list file")
parser.add_argument("--num_classes", default=81, type=int, help="number of classes")
parser.add_argument("--crop_size", default=320, type=int, help="crop_size in training")
parser.add_argument("--train_set", default="train", type=str, help="training split")
parser.add_argument("--val_set", default="val_part", type=str, help="validation split")
parser.add_argument("--spg", default=4, type=int, help="samples_per_gpu")

### optimizer utils
parser.add_argument("--optimizer", default='PolyWarmupAdamW', type=str, help="optimizer")
parser.add_argument("--lr", default=1e-4, type=float, help="learning rate")
parser.add_argument("--warmup_lr", default=1e-6, type=float, help="warmup_lr")
parser.add_argument("--wt_decay", default=1e-2, type=float, help="weights decay")
parser.add_argument("--betas", default=(0.9, 0.999), help="betas for Adam")
parser.add_argument("--power", default=1, type=float, help="power factor for poly scheduler")
parser.add_argument("--local_rank", "--local-rank", default=-1, type=int, help="local_rank")
parser.add_argument("--num_workers", default=4, type=int, help="num_workers")
parser.add_argument('--backend', default='nccl')

### main-module ablation
parser.add_argument("--use_tpe", default=1, type=int,
                    help="1: enable static TSE plus optional AAR; 0: use raw CLIP class text")
parser.add_argument("--use_lac", default=1, type=int,
                    help="1: use HLA-Adapter; 0: use original fixed SegFormer fusion")

### AAR
parser.add_argument("--use_aar", action="store_true", help="enable adaptive attribute routing")
parser.add_argument("--aar_topk", default=16, type=int, help="top-k routed attributes")
parser.add_argument("--aar_tau", default=1.0, type=float, help="temperature for AAR")
parser.add_argument("--aar_lambda", default=1.0, type=float, help="attribute residual weight")

### hybrid attention
parser.add_argument("--hybrid_gate", default=0.2, type=float, help="qk-vs-svc fusion gate")
parser.add_argument("--svc_wq", default=0.3333333333, type=float, help="weight of q-q branch")
parser.add_argument("--svc_wk", default=0.3333333333, type=float, help="weight of k-k branch")
parser.add_argument("--svc_wv", default=0.3333333333, type=float, help="weight of v-v branch")
parser.add_argument("--patch_only_hybrid", default=1, type=int, help="1: patch-patch only; 0: all tokens")
parser.add_argument("--lvc_beta", default=1.0, type=float, help="beta for lvc bias")
parser.add_argument("--lvc_gamma", default=3.0, type=float, help="gamma for lvc bias")

### hybrid ablation
parser.add_argument("--use_hybrid", default=1, type=int, help="1: use hybrid attention; 0: strict original CLIP attention only")
parser.add_argument("--use_lvc", default=1, type=int, help="1: use LVC/ex_feats bias; 0: disable LVC/ex_feats bias")



def normalize_ablation_args(args):
    args.use_tpe = bool(args.use_tpe)
    args.use_lac = bool(args.use_lac)

    # AAR is the dynamic component of TPE. A TPE-off run must use raw text only.
    if not args.use_tpe:
        args.use_aar = False

    # LVC injects HLA-derived external features into attention, so it is disabled
    # together with the LAC module for a clean main-module ablation.
    if not args.use_lac:
        args.use_lvc = 0

    return args

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_local_rank(args):
    if args.local_rank is not None and args.local_rank >= 0:
        return args.local_rank
    return int(os.environ.get("LOCAL_RANK", 0))


def configure_hybrid_attention(model, args):
    configured = 0
    root = model.module if hasattr(model, "module") else model

    for m in root.modules():
        if hasattr(m, "set_hybrid_config"):
            m.set_hybrid_config(
                hybrid_gate=args.hybrid_gate,
                svc_weights=(args.svc_wq, args.svc_wk, args.svc_wv),
                patch_only_hybrid=bool(args.patch_only_hybrid),
                lvc_beta=args.lvc_beta,
                lvc_gamma=args.lvc_gamma,
                use_hybrid=bool(args.use_hybrid),
                use_lvc=bool(args.use_lvc),
            )
            configured += 1

    return configured


def gather_affinity_stats(aff_mask, aff_weight, ignore_index=255, ref_valid_mask=None):
    with torch.no_grad():
        device = aff_mask.device

        valid_mask = (aff_mask != ignore_index)
        pos_mask = (aff_mask == 1) & valid_mask
        neg_mask = (aff_mask == 0) & valid_mask

        valid_pairs = valid_mask.sum().float()
        total_pairs = torch.tensor(float(valid_mask.numel()), device=device)
        pos_pairs = pos_mask.sum().float()
        neg_pairs = neg_mask.sum().float()

        if valid_mask.any().item():
            weight_sum = aff_weight[valid_mask].sum().float()
        else:
            weight_sum = torch.tensor(0.0, device=device)

        if ref_valid_mask is not None:
            ref_valid_pairs = ref_valid_mask.sum().float()
        else:
            ref_valid_pairs = torch.tensor(-1.0, device=device)

        reduce_list = [valid_pairs, total_pairs, pos_pairs, neg_pairs, weight_sum]
        if ref_valid_mask is not None:
            reduce_list.append(ref_valid_pairs)

        if dist.is_available() and dist.is_initialized():
            for item in reduce_list:
                dist.all_reduce(item, op=dist.ReduceOp.SUM)

        valid_pairs_v = float(valid_pairs.item())
        total_pairs_v = float(total_pairs.item())
        pos_pairs_v = float(pos_pairs.item())
        neg_pairs_v = float(neg_pairs.item())
        weight_sum_v = float(weight_sum.item())
        ref_valid_pairs_v = float(ref_valid_pairs.item())

        stats = {
            "valid_pairs": int(valid_pairs_v),
            "total_pairs": int(total_pairs_v),
            "pos_pairs": int(pos_pairs_v),
            "neg_pairs": int(neg_pairs_v),
            "valid_pair_ratio": valid_pairs_v / max(total_pairs_v, 1.0),
            "pos_pair_ratio": pos_pairs_v / max(valid_pairs_v, 1.0),
            "neg_pair_ratio": neg_pairs_v / max(valid_pairs_v, 1.0),
            "mean_pair_weight": weight_sum_v / max(valid_pairs_v, 1.0),
            "agreement_keep_ratio": 1.0 if ref_valid_mask is None else valid_pairs_v / max(ref_valid_pairs_v, 1.0),
        }
        return stats


def train(args=None):
    raise NotImplementedError


if __name__ == "__main__":
    args = normalize_ablation_args(parser.parse_args())
    args.local_rank = get_local_rank(args)

    timestamp_1 = "{0:%Y-%m}".format(datetime.datetime.now())
    timestamp_2 = "{0:%d-%H-%M-%S}".format(datetime.datetime.now())
    dataset = os.path.basename(args.list_folder)
    exp_tag = f'{dataset}_{args.log_tag}' if 'debug' in args.log_tag else f'{dataset}_{args.log_tag}_{timestamp_2}'
    args.work_dir = os.path.join(args.work_dir, f'{args.dataset_name}', timestamp_1, exp_tag)
    args.ckpt_dir = os.path.join(args.work_dir, "checkpoints")
    args.pred_dir = os.path.join(args.work_dir, "predictions")
    args.tb_dir = os.path.join(args.work_dir, "tensorboards")

    if args.local_rank == 0:
        os.makedirs(args.ckpt_dir, exist_ok=True)
        os.makedirs(args.pred_dir, exist_ok=True)
        os.makedirs(args.tb_dir, exist_ok=True)

        setup_logger(filename=os.path.join(args.work_dir, 'train.log'))
        logging.info('Pytorch version: %s' % torch.__version__)
        logging.info("GPU type: %s" % (torch.cuda.get_device_name(0)))
        logging.info('\nargs: %s' % args)

    setup_seed(args.seed)
    train(args=args)
