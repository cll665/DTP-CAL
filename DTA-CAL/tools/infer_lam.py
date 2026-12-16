
import argparse
import os
import sys
import logging
import warnings
from collections import OrderedDict

sys.path.append("./")
warnings.filterwarnings("ignore")

import imageio.v2 as imageio
import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import voc, coco
from model.model_excel import ExCEL_model
from utils import evaluate, imutils
from utils.affutils import refine_cams_with_aff, refine_cams_with_bkg_weclip
from utils.camutils import cure_attr_map_flip
from utils.dcrf import DenseCRF
from utils.PAR import PAR
from utils.pyutils import (
    setup_logger,
    format_tabs_multi_metircs,
)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v is None:
        return True

    v = str(v).lower()
    if v in ["yes", "true", "t", "1", "y"]:
        return True
    if v in ["no", "false", "f", "0", "n"]:
        return False

    raise argparse.ArgumentTypeError("Boolean value expected.")


parser = argparse.ArgumentParser()

# basic
parser.add_argument(
    "--model_path",
    default="./00_sota/voc/checkpoints/model_iter_30000.pth",
    type=str,
    help="model_path",
)
parser.add_argument("--model", default="ExCEL_ViT-B/16", type=str, help="custom clip")
parser.add_argument("--dataset_name", default="pascal_voc", type=str, help="dataset name")
parser.add_argument(
    "--attr_json",
    default="./attributes_text/descriptors_pascal_voc_gpt4.0_cluster_a_photo_of4.json",
    type=str,
    help="attribute json",
)
parser.add_argument("--num_attri", default=112, type=int, help="number of attribution tokens")
parser.add_argument("--embedding_dim", default=256, type=int, help="embedding dim")
parser.add_argument("--in_channels", default=768, type=int, help="backbone channels")
parser.add_argument("--resize_size", default=320, type=int, help="resize size")

# main-module ablation; must match the checkpoint architecture.
parser.add_argument("--use_tpe", default=1, type=int,
                    help="1: static TSE plus optional AAR; 0: raw CLIP class text")
parser.add_argument("--use_lac", default=1, type=int,
                    help="1: HLA/LAC path; 0: fixed fusion without affinity calibration")

# inference
parser.add_argument("--infer_set", default="val", type=str, help="infer set: train / val / test")
parser.add_argument(
    "--training_free",
    default=True,
    type=str2bool,
    help="true: training-free LAM; false: use optimized checkpoint",
)
parser.add_argument(
    "--refine_with_aff",
    default=True,
    type=str2bool,
    help="whether to refine LAM with affinity",
)
parser.add_argument("--crf_post", default=False, type=str2bool, help="whether to use CRF post-processing")
parser.add_argument("--save_cls_specific_cam", default=True, type=str2bool, help="save class-specific CAM images")
parser.add_argument("--save_cam", default=False, type=str2bool, help="save CAM images")

# dataset
parser.add_argument("--data_folder", default="./data/VOC2012/", type=str, help="dataset folder")
parser.add_argument("--list_folder", default="datasets/voc", type=str, help="train/val/test list folder")
parser.add_argument("--num_classes", default=21, type=int, help="number of classes")
parser.add_argument("--ignore_index", default=255, type=int, help="ignore index")
parser.add_argument("--bkg_thre", default=0.5, type=float, help="background threshold")
parser.add_argument("--crop_size", default=320, type=int, help="crop size")
parser.add_argument("--num_workers", default=2, type=int, help="num workers")

# distributed
parser.add_argument("--nproc_per_node", default=1, type=int, help="nproc_per_node")
parser.add_argument("--local_rank", "--local-rank", default=-1, type=int, help="local rank")
parser.add_argument("--backend", default="nccl", type=str, help="distributed backend")

# AAR
parser.add_argument("--use_aar", default=False, nargs="?", const=True, type=str2bool, help="enable adaptive attribute routing")
parser.add_argument("--aar_topk", default=12, type=int, help="top-k routed attributes")
parser.add_argument("--aar_tau", default=1.0, type=float, help="temperature for AAR")
parser.add_argument("--aar_lambda", default=1.0, type=float, help="attribute residual weight")

# hybrid attention
parser.add_argument("--hybrid_gate", default=0.2, type=float, help="qk-vs-svc fusion gate")
parser.add_argument("--svc_wq", default=0.3333333333, type=float, help="weight of q-q branch")
parser.add_argument("--svc_wk", default=0.3333333333, type=float, help="weight of k-k branch")
parser.add_argument("--svc_wv", default=0.3333333333, type=float, help="weight of v-v branch")
parser.add_argument("--patch_only_hybrid", default=1, type=int, help="1: patch-patch only; 0: all tokens")
parser.add_argument("--lvc_beta", default=1.0, type=float, help="beta for LVC bias")
parser.add_argument("--lvc_gamma", default=3.0, type=float, help="gamma for LVC bias")

# hybrid / LVC switch
parser.add_argument("--use_hybrid", default=1, type=int, help="1: use hybrid attention; 0: original CLIP attention")
parser.add_argument("--use_lvc", default=1, type=int, help="1: use LVC/ex_feats bias; 0: disable LVC")


def normalize_ablation_args(args):
    args.use_tpe = bool(args.use_tpe)
    args.use_lac = bool(args.use_lac)

    if not args.use_tpe:
        args.use_aar = False

    if not args.use_lac:
        args.use_lvc = 0

    return args


def get_local_rank(args):
    if "LOCAL_RANK" in os.environ:
        return int(os.environ["LOCAL_RANK"])
    if args.local_rank is not None and args.local_rank >= 0:
        return args.local_rank
    return 0


def is_dist_ready():
    return dist.is_available() and dist.is_initialized()


def is_main_process(args):
    return args.local_rank == 0


def init_distributed(args):
    args.local_rank = get_local_rank(args)

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        torch.cuda.set_device(args.local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend=args.backend)
        args.world_size = dist.get_world_size()
        args.rank = dist.get_rank()
    else:
        torch.cuda.set_device(args.local_rank)
        args.world_size = 1
        args.rank = 0

    return args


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


def load_checkpoint_safely(model, model_path):
    loaded = torch.load(model_path, map_location="cpu")

    if isinstance(loaded, dict) and "state_dict" in loaded:
        trained_state_dict = loaded["state_dict"]
    elif isinstance(loaded, dict) and "model" in loaded:
        trained_state_dict = loaded["model"]
    else:
        trained_state_dict = loaded

    new_state_dict = OrderedDict()
    for k, v in trained_state_dict.items():
        k = k.replace("module.", "")

        # keep original behavior
        if "encoder.visual.positional_embedding" not in k:
            new_state_dict[k] = v

    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)

    logging.info("Checkpoint loaded from: %s", model_path)
    logging.info("Missing keys: %s", missing)
    logging.info("Unexpected keys: %s", unexpected)

    bad_missing = [
        k for k in missing
        if any(s in k.lower() for s in ["aar", "router", "adaptive"])
    ]

    if len(bad_missing) > 0:
        raise RuntimeError(
            "Important AAR/router keys are missing from checkpoint: %s" % bad_missing
        )

    return missing, unexpected


def log_tse_check(model):
    root = model.module if hasattr(model, "module") else model

    if hasattr(root, "text_attr") and hasattr(root, "integral_text_features"):
        with torch.no_grad():
            raw_text = F.normalize(root.integral_text_features, dim=1).permute(1, 0)
            tse_diff = (root.text_attr - raw_text).abs().max().item()

        logging.info("TSE check | max diff text_attr vs raw_text = %.8f", tse_diff)

        if tse_diff == 0:
            logging.warning("TSE check diff is 0. This looks like w/o TSE.")
    else:
        logging.warning("TSE check skipped because text_attr or integral_text_features was not found.")


def flip_attr_maps(attr_maps):
    """
    attr_maps expected shape: [B, N, C], where N = H * W.
    Flip spatial width dimension and flatten back.
    """
    if attr_maps.dim() != 3:
        return attr_maps

    b, n, c = attr_maps.shape
    size = int(n ** 0.5)

    if size * size != n:
        return attr_maps

    attr_maps = attr_maps.reshape(b, size, size, c)
    attr_maps = attr_maps.flip(2)
    attr_maps = attr_maps.reshape(b, n, c)

    return attr_maps


def cure_attr_map_flip_compatible(model, inputs, cls_labels):
    """
    Prefer project implementation cure_attr_map_flip() if it already supports cls_labels.
    If not, fallback to a safe flip-average version that still passes cls_labels into model.
    """
    try:
        return cure_attr_map_flip(model, inputs, cls_labels=cls_labels)
    except TypeError:
        pass

    try:
        root = model.module if hasattr(model, "module") else model
        return cure_attr_map_flip(root, inputs, cls_labels=cls_labels)
    except TypeError:
        pass

    logging.warning(
        "utils.camutils.cure_attr_map_flip() does not accept cls_labels. "
        "Fallback to internal flip-average attr map inference."
    )

    with torch.no_grad():
        _, _, attr_maps_raw, _, _ = model(inputs, cls_labels=cls_labels)
        _, _, attr_maps_flip, _, _ = model(inputs.flip(-1), cls_labels=cls_labels)

        attr_maps_flip = flip_attr_maps(attr_maps_flip)
        attr_maps = (attr_maps_raw + attr_maps_flip) / 2.0

    return attr_maps


def gather_objects_from_all_ranks(obj):
    if not is_dist_ready():
        return [obj]

    gathered = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, obj)
    return gathered


def build_validation(model=None, par=None, val_loader=None, device="cuda", args=None):
    local_gts = []
    local_preds = []

    color_map = plt.get_cmap("jet")
    cat_list = voc.class_list if "voc" in args.dataset_name else coco.class_list

    use_lac = bool(args.use_lac)
    model.eval()

    with torch.no_grad():
        for _, data in tqdm(
            enumerate(val_loader),
            total=len(val_loader),
            ncols=100,
            ascii=" >=",
            disable=not is_main_process(args),
        ):
            name, inputs, labels, cls_labels = data

            # original image for visualization
            img = imutils.denormalize_img(inputs)[0].permute(1, 2, 0).numpy()

            inputs = F.interpolate(
                inputs,
                size=[args.resize_size, args.resize_size],
                mode="bilinear",
                align_corners=False,
            )
            inputs = inputs.to(device, non_blocking=True)
            cls_labels = cls_labels.to(device, non_blocking=True)

            _, ex_feats, attr_maps_raw, attn_weights, attn_pred = model(
                inputs,
                cls_labels=cls_labels,
            )

            if args.training_free:
                # raw LAM from current model
                attr_maps_raw = attr_maps_raw
            elif not use_lac:
                # Strict w/o LAC does not use the second external-feature CAM pass.
                attr_maps_raw = attr_maps_raw
            else:
                # optimized LAM with checkpoint; keep cls_labels for AAR consistency
                attr_maps_raw = cure_attr_map_flip_compatible(
                    model=model,
                    inputs=inputs,
                    cls_labels=cls_labels,
                )

            attr_aff_labels = None
            normed_attr_maps = None
            cls_lst = None

            for i, attr_map in enumerate(attr_maps_raw):
                cls_label = cls_labels[i]
                attn_weight = attn_weights[:, i, ...]
                seg_attn = attn_pred[i, ...].unsqueeze(0) if use_lac else None

                if args.training_free:
                    seg_attn = None

                if args.refine_with_aff:
                    refined_attr_maps, cls_lst = refine_cams_with_aff(
                        attr_map,
                        attn_weight,
                        cls_label,
                        size=inputs.shape[2:],
                        seg_attn=seg_attn,
                        caa_thre=0.79,
                    )
                else:
                    raise NotImplementedError(
                        "--refine_with_aff false is not safely supported in this Full AAR/Hybrid infer_lam.py. "
                        "Use --refine_with_aff true."
                    )

                attr_aff_labels, normed_attr_maps = refine_cams_with_bkg_weclip(
                    refined_attr_maps,
                    inputs[i],
                    cls_lst,
                    par,
                    labels.shape[-2:],
                )

                pred_np = np.squeeze(attr_aff_labels.cpu().numpy()).astype(np.uint8)

                imageio.imsave(
                    os.path.join(args.segs_dir, name[0] + ".png"),
                    pred_np,
                )
                imageio.imsave(
                    os.path.join(args.segs_rgb_dir, name[0] + ".png"),
                    imutils.encode_cmap(pred_np).astype(np.uint8),
                )

                if args.save_cam:
                    resized_attr_maps = normed_attr_maps[1:, ...]  # exclude background
                    cam_np = torch.max(resized_attr_maps, dim=0)[0].cpu().numpy()
                    cam_rgb = color_map(cam_np)[:, :, :3] * 255

                    alpha = 0.5
                    cam_rgb = alpha * cam_rgb + (1 - alpha) * img

                    if not args.save_cls_specific_cam:
                        imageio.imsave(
                            os.path.join(args.cam_dir, name[0] + ".jpg"),
                            cam_rgb.astype(np.uint8),
                        )
                    else:
                        for cam, idx in zip(resized_attr_maps, cls_lst):
                            cam_np = cam.cpu().numpy()
                            cam_rgb = color_map(cam_np)[:, :, :3] * 255

                            alpha = 0.6
                            cam_rgb = alpha * cam_rgb + (1 - alpha) * img

                            class_name = cat_list[int(idx) + 1]
                            imageio.imsave(
                                os.path.join(args.cs_cam_dir, name[0] + f"_{class_name}.jpg"),
                                cam_rgb.astype(np.uint8),
                            )

            local_preds += list(attr_aff_labels.cpu().numpy().astype(np.int16))
            local_gts += list(labels.cpu().numpy().astype(np.int16))

            if args.crf_post:
                keys_gt = cls_lst
                valid_lam = normed_attr_maps

                if torch.is_tensor(keys_gt):
                    keys_np = keys_gt.cpu().numpy()
                else:
                    keys_np = np.array(keys_gt)

                np.save(
                    os.path.join(args.logits_dir, name[0] + ".npy"),
                    {
                        "valid_lam": valid_lam.cpu().numpy(),
                        "keys_gt": keys_np,
                    },
                )

    gathered_gts = gather_objects_from_all_ranks(local_gts)
    gathered_preds = gather_objects_from_all_ranks(local_preds)

    if not is_main_process(args):
        return None

    gts = []
    preds = []

    for item in gathered_gts:
        gts.extend(item)

    for item in gathered_preds:
        preds.extend(item)

    attr_aff_score = evaluate.scores(gts, preds, num_classes=args.num_classes)

    tab_results = format_tabs_multi_metircs(
        [attr_aff_score],
        ["confusion", "precision", "recall", "iou"],
        cat_list=cat_list,
    )

    logging.info("Training_free:%s, LAM_score:", args.training_free)
    logging.info("\n" + tab_results)

    return tab_results


def validate(args=None):
    args = init_distributed(args)
    args = normalize_ablation_args(args)

    device = torch.device("cuda", args.local_rank)

    val_dataset = voc.VOC12SegDataset(
        root_dir=args.data_folder,
        name_list_dir=args.list_folder,
        split=args.infer_set,
        stage=args.infer_set,
        aug=False,
        ignore_index=args.ignore_index,
        num_classes=args.num_classes,
    )

    model = ExCEL_model(
        clip_model=args.model,
        embedding_dim=args.embedding_dim,
        in_channels=args.in_channels,
        dataset_name=args.dataset_name,
        num_classes=args.num_classes,
        num_atrr_clusters=args.num_attri,
        json_file=args.attr_json,
        img_size=args.resize_size,
        mode=args.infer_set,
        device="cuda",
        use_tpe=args.use_tpe,
        use_lac=args.use_lac,
        use_aar=args.use_aar,
        aar_topk=args.aar_topk,
        aar_tau=args.aar_tau,
        aar_lambda=args.aar_lambda,
    )

    configured_blocks = configure_hybrid_attention(model, args)

    if is_main_process(args):
        logging.info(
            "Infer LAM Config | training_free=%s | TPE=%s | AAR=%s | Hybrid=%s | LAC=%s | LVC=%s | configured_blocks=%d",
            bool(args.training_free),
            bool(args.use_tpe),
            bool(args.use_aar),
            bool(args.use_hybrid),
            bool(args.use_lac),
            bool(args.use_lvc),
            configured_blocks,
        )

        logging.info(
            "AAR config | topk=%d | tau=%.4f | lambda=%.4f",
            args.aar_topk,
            args.aar_tau,
            args.aar_lambda,
        )

        logging.info(
            "Hybrid config | gate=%.4f | svc=(%.4f, %.4f, %.4f) | patch_only=%s | lvc_beta=%.4f | lvc_gamma=%.4f",
            args.hybrid_gate,
            args.svc_wq,
            args.svc_wk,
            args.svc_wv,
            bool(args.patch_only_hybrid),
            args.lvc_beta,
            args.lvc_gamma,
        )

    if bool(args.use_hybrid) and configured_blocks == 0:
        raise RuntimeError(
            "use_hybrid=True, but no module with set_hybrid_config() was found. "
            "This infer_lam.py is not running your custom Hybrid Full model."
        )

    if not args.training_free:
        load_checkpoint_safely(model, args.model_path)
        if is_main_process(args):
            log_tse_check(model)
    else:
        if is_main_process(args):
            logging.info("training_free=True, skip checkpoint loading.")

    model.to(device)
    model.eval()

    if is_dist_ready():
        model = DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=False,
        )

        n_gpus = dist.get_world_size()
        split_dataset = [
            torch.utils.data.Subset(val_dataset, np.arange(i, len(val_dataset), n_gpus))
            for i in range(n_gpus)
        ]
        current_dataset = split_dataset[args.local_rank]
    else:
        current_dataset = val_dataset

    val_loader = DataLoader(
        current_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False,
    )

    par = PAR(num_iter=20, dilations=[1, 2, 4, 8, 12, 24]).cuda()

    build_validation(
        model=model,
        par=par,
        val_loader=val_loader,
        device=device,
        args=args,
    )

    torch.cuda.empty_cache()

    if is_dist_ready():
        dist.barrier()

    if args.crf_post and is_main_process(args):
        crf_proc(args)

    if is_dist_ready():
        dist.barrier()

    return True


def crf_proc(args):
    print("crf post-processing...")
    logging.info("crf post-processing...")

    txt_name = os.path.join(args.list_folder, args.infer_set) + ".txt"
    with open(txt_name) as f:
        name_list = [x for x in f.read().split("\n") if x]

    images_path = os.path.join(args.data_folder, "JPEGImages")
    labels_path = os.path.join(args.data_folder, "SegmentationClassAug")

    post_processor = DenseCRF(
        iter_max=10,
        pos_xy_std=1,
        pos_w=3,
        bi_xy_std=67,
        bi_rgb_std=3,
        bi_w=4,
    )

    def _job(i):
        name = name_list[i]

        logit_name = os.path.join(args.logits_dir, name + ".npy")
        logit_ = np.load(logit_name, allow_pickle=True).item()

        lams = logit_["valid_lam"]
        keys = logit_["keys_gt"]

        image_name = os.path.join(images_path, name + ".jpg")
        image = imageio.imread(image_name).astype(np.float32)

        label_name = os.path.join(labels_path, name + ".png")

        if "test" in args.infer_set:
            label = image[:, :, 0]
        else:
            label = imageio.imread(label_name)

        prob = lams

        image = image.astype(np.uint8)
        prob = post_processor(image, prob)

        pred = np.argmax(prob, axis=0)

        keys = np.array(keys)
        keys = np.pad(keys + 1, (1, 0), mode="constant")

        pred_crf = keys[pred].astype(np.uint8)

        imageio.imsave(
            os.path.join(args.segs_crf_rgb_dir, name + ".png"),
            imutils.encode_cmap(np.squeeze(pred_crf)).astype(np.uint8),
        )

        imageio.imsave(
            os.path.join(args.segs_crf_dir, name + ".png"),
            np.squeeze(pred_crf).astype(np.uint8),
        )

        return pred_crf.astype(np.int16), label.astype(np.int16)

    n_jobs = max(1, int(os.cpu_count() * 0.6))

    results = joblib.Parallel(
        n_jobs=n_jobs,
        verbose=10,
        pre_dispatch="all",
    )([joblib.delayed(_job)(i) for i in range(len(name_list))])

    preds, gts = zip(*results)

    crf_score = evaluate.scores(gts, preds, num_classes=args.num_classes)

    logging.info("crf_seg_score:")

    metrics_tab_crf = format_tabs_multi_metircs(
        [crf_score],
        ["confusion", "precision", "recall", "iou"],
        cat_list=voc.class_list,
    )

    logging.info("\n" + metrics_tab_crf)

    return crf_score


def build_output_dirs(args):
    base_dir = args.model_path.split("checkpoints/")[0] + f"/{args.infer_set}/"
    cpt_name = args.model_path.split("checkpoints/")[-1].replace(".pth", "")

    if args.training_free:
        tag = "lam_training_free/aff_lam" if args.refine_with_aff else "lam_training_free/seeds_lam"
    else:
        tag = "lam_optimized/aff_lam" if args.refine_with_aff else "lam_optimized/seeds_lam"

    args.base_dir = base_dir
    args.cpt_name = cpt_name
    args.tag = tag

    args.logits_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_{tag}_logits")
    args.segs_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_{tag}_segs/seg_preds")
    args.segs_rgb_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_{tag}_segs/seg_preds_rgb")
    args.segs_crf_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_{tag}_segs/segcrf_preds")
    args.segs_crf_rgb_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_{tag}_segs/segcrf_preds_rgb")

    args.cam_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_{tag}_img")
    args.cs_cam_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_{tag}_class_specific_img")
    args.log_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_{tag}_results.log")

    os.makedirs(args.logits_dir, exist_ok=True)
    os.makedirs(args.segs_dir, exist_ok=True)
    os.makedirs(args.segs_rgb_dir, exist_ok=True)
    os.makedirs(args.segs_crf_dir, exist_ok=True)
    os.makedirs(args.segs_crf_rgb_dir, exist_ok=True)
    os.makedirs(args.cam_dir, exist_ok=True)

    if args.save_cls_specific_cam:
        os.makedirs(args.cs_cam_dir, exist_ok=True)

    return args


if __name__ == "__main__":
    args = parser.parse_args()
    args.local_rank = get_local_rank(args)

    args = build_output_dirs(args)

    setup_logger(filename=args.log_dir)

    if args.local_rank == 0:
        logging.info("Pytorch version: %s", torch.__version__)
        logging.info("GPU type: %s", torch.cuda.get_device_name(0))
        logging.info("\nargs: %s", args)

    validate(args=args)

    if is_dist_ready():
        dist.destroy_process_group()
