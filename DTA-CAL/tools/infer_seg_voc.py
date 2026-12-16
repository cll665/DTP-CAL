
import argparse
import os
import sys
import logging
sys.path.append("./")

from collections import OrderedDict
import imageio.v2 as imageio
import joblib
import numpy as np
import torch
import torch.nn.functional as F
from datasets import voc
from model.model_excel import ExCEL_model
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils import evaluate, imutils
from utils.dcrf import DenseCRF
from utils.pyutils import format_tabs_multi_metircs, setup_logger, convert_test_seg2RGB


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
    default="./checkpoints/voc/model_iter_30000.pth",
    type=str,
    help="model_path"
)
parser.add_argument("--model", default="ExCEL_ViT-B/16", type=str, help="custom clip")
parser.add_argument("--dataset_name", default="pascal_voc", type=str, help="dataset name")
parser.add_argument(
    "--attr_json",
    default="./attributes_text/descriptors_pascal_voc_gpt4.0_cluster_a_photo_of4.json",
    type=str,
    help="attribute json"
)
parser.add_argument("--num_attri", default=112, type=int, help="number of attribution tokens")
parser.add_argument("--embedding_dim", default=256, type=int, help="embedding dim")
parser.add_argument("--in_channels", default=768, type=int, help="backbone channels")

# main-module ablation; must match the checkpoint architecture.
parser.add_argument("--use_tpe", default=1, type=int,
                    help="1: static TSE plus optional AAR; 0: raw CLIP class text")
parser.add_argument("--use_lac", default=1, type=int,
                    help="1: HLA/LAC path; 0: original fixed SegFormer fusion")

# inference
parser.add_argument("--crf_post", default=False, type=str2bool, help="whether to use CRF post-processing")
parser.add_argument("--resize_size", default=320, type=int, help="resize size")
parser.add_argument("--scales", default=[0.7, 1.0, 1.2, 1.5], help="multi-scales for segmentation")
parser.add_argument("--infer_set", default="val", type=str, choices=["val", "test"], help="infer set")

# dataset
parser.add_argument("--data_folder", default="./data/VOC2012/", type=str, help="VOC train/val folder")
parser.add_argument("--test_data_folder", default="./data/VOC2012/", type=str, help="VOC test folder")
parser.add_argument("--list_folder", default="datasets/voc", type=str, help="train/val/test list folder")
parser.add_argument("--pooling", default="gmp", type=str, help="pooling method")
parser.add_argument("--pretrained", default=True, type=str2bool, help="use pretrained weights")
parser.add_argument("--num_classes", default=21, type=int, help="number of classes")
parser.add_argument("--ignore_index", default=255, type=int, help="ignore index")
parser.add_argument("--num_workers", default=8, type=int, help="num workers")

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

# hybrid / LVC ablation switch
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

        # keep the original behavior: skip CLIP positional embedding if needed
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
            logging.warning(
                "TSE check diff is 0. This looks like w/o TSE, not Full TSE."
            )
    else:
        logging.warning(
            "TSE check skipped because text_attr or integral_text_features was not found."
        )


def _forward_multiscale(model, inputs, cls_label, args):
    _, _, h, w = inputs.shape
    seg_list = []
    
    if cls_label.dim() == 1:
        cls_label = cls_label.unsqueeze(0)
    
    
    # base scale
    _h, _w = args.resize_size, args.resize_size
    _inputs = F.interpolate(inputs, size=[_h, _w], mode="bilinear", align_corners=False)

    inputs_cat = torch.cat([_inputs, _inputs.flip(-1)], dim=0)
    cls_label_cat = torch.cat([cls_label, cls_label], dim=0)

    segs = model(inputs_cat, cls_labels=cls_label_cat)[0]
    segs = F.interpolate(segs, size=(h, w), mode="bilinear", align_corners=False)

    seg = (segs[:1, ...] + segs[1:, ...].flip(-1)) / 2
    seg_list.append(seg)

    # extra scales
    for sc in args.scales:
        if float(sc) == 1.0:
            continue

        _h, _w = int(args.resize_size * float(sc)), int(args.resize_size * float(sc))
        _inputs = F.interpolate(inputs, size=[_h, _w], mode="bilinear", align_corners=False)

        inputs_cat = torch.cat([_inputs, _inputs.flip(-1)], dim=0)
        cls_label_cat = torch.cat([cls_label, cls_label], dim=0)

        segs = model(inputs_cat, cls_labels=cls_label_cat)[0]
        segs = F.interpolate(segs, size=(h, w), mode="bilinear", align_corners=False)

        seg = (segs[:1, ...] + segs[1:, ...].flip(-1)) / 2
        seg_list.append(seg)

    segs = torch.mean(torch.stack(seg_list, dim=0), dim=0)
    return segs


def _validate(model=None, data_loader=None, args=None):
    model.eval()

    with torch.no_grad():
        model.cuda()

        gts, seg_pred = [], []

        for idx, data in tqdm(enumerate(data_loader), total=len(data_loader), ncols=100, ascii=" >="):
            name, inputs, labels, cls_label = data

            inputs = inputs.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)
            cls_label = cls_label.cuda(non_blocking=True)

            segs = _forward_multiscale(model, inputs, cls_label, args)

            if args.crf_post:
                np.save(
                    os.path.join(args.logits_dir, name[0] + ".npy"),
                    {"msc_seg": segs.cpu().numpy()}
                )
            else:
                prob = F.softmax(segs, dim=1)[0].cpu().numpy()
                pred = np.argmax(prob, axis=0).astype(np.uint8)

                if args.infer_set == "test":
                    convert_test_seg2RGB(
                        np.squeeze(pred).astype(np.uint8),
                        os.path.join(args.test_segs_dir, name[0] + ".png")
                    )
                else:
                    resized_segs = F.interpolate(
                        segs,
                        size=labels.shape[1:],
                        mode="bilinear",
                        align_corners=False
                    )

                    pred = torch.argmax(resized_segs, dim=1)[0].cpu().numpy().astype(np.uint8)

                    seg_pred.append(pred.astype(np.int16))
                    gts += list(labels.cpu().numpy().astype(np.int16))

                    imageio.imsave(
                        os.path.join(args.segs_dir, name[0] + ".png"),
                        pred
                    )
                    imageio.imsave(
                        os.path.join(args.segs_rgb_dir, name[0] + ".png"),
                        imutils.encode_cmap(pred).astype(np.uint8)
                    )

        if args.infer_set == "test":
            logging.info("Test set has no ground truth. Skip raw segmentation mIoU.")
            return None

        seg_score = evaluate.scores(gts, seg_pred)
        logging.info("raw_seg_score:")
        metrics_tab = format_tabs_multi_metircs(
            [seg_score],
            ["confusion", "precision", "recall", "iou"],
            cat_list=voc.class_list
        )
        logging.info("\n" + metrics_tab)

        return seg_score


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
        logit = np.load(logit_name, allow_pickle=True).item()
        logit = logit["msc_seg"]

        image_name = os.path.join(images_path, name + ".jpg")
        image = imageio.imread(image_name).astype(np.float32)

        logit = torch.FloatTensor(logit)
        prob = F.softmax(logit, dim=1)[0].numpy()

        image_uint8 = image.astype(np.uint8)
        prob = post_processor(image_uint8, prob)
        pred = np.argmax(prob, axis=0).astype(np.uint8)

        imageio.imsave(
            os.path.join(args.segs_dir, name + ".png"),
            np.squeeze(pred).astype(np.uint8)
        )
        imageio.imsave(
            os.path.join(args.segs_rgb_dir, name + ".png"),
            imutils.encode_cmap(np.squeeze(pred)).astype(np.uint8)
        )

        if args.infer_set == "test":
            convert_test_seg2RGB(
                np.squeeze(pred).astype(np.uint8),
                os.path.join(args.test_segs_dir, name + ".png")
            )
            return None

        label_name = os.path.join(labels_path, name + ".png")
        label = imageio.imread(label_name)

        return pred.astype(np.int16), label.astype(np.int16)

    n_jobs = max(1, int(os.cpu_count() * 0.6))
    results = joblib.Parallel(
        n_jobs=n_jobs,
        verbose=10,
        pre_dispatch="all"
    )([joblib.delayed(_job)(i) for i in range(len(name_list))])

    if args.infer_set == "test":
        logging.info("Test set has no ground truth. Skip CRF segmentation mIoU.")
        return None

    results = [r for r in results if r is not None]
    preds, gts = zip(*results)

    crf_score = evaluate.scores(gts, preds)
    logging.info("crf_seg_score:")
    metrics_tab_crf = format_tabs_multi_metircs(
        [crf_score],
        ["confusion", "precision", "recall", "iou"],
        cat_list=voc.class_list
    )
    logging.info("\n" + metrics_tab_crf)

    return crf_score


def validate(args=None):
    val_dataset = voc.VOC12SegDataset(
        root_dir=args.data_folder,
        name_list_dir=args.list_folder,
        split=args.infer_set,
        stage=args.infer_set,
        aug=False,
        ignore_index=args.ignore_index,
        num_classes=args.num_classes,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False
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

    logging.info(
        "Infer Config | TPE=%s | AAR=%s | Hybrid=%s | LAC=%s | LVC=%s | configured_blocks=%d",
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
            "This inference is not running your custom Hybrid Full model."
        )

    load_checkpoint_safely(model, args.model_path)
    log_tse_check(model)

    model.cuda()
    model.eval()

    seg_score = _validate(model=model, data_loader=val_loader, args=args)
    torch.cuda.empty_cache()

    if args.crf_post:
        crf_score = crf_proc(args)
    else:
        crf_score = None

    return seg_score, crf_score


if __name__ == "__main__":
    args = normalize_ablation_args(parser.parse_args())

    # make sure scales are floats if passed as tuple/list-like default
    args.scales = [float(s) for s in args.scales]

    base_dir = args.model_path.split("checkpoints/")[0] + f"/{args.infer_set}/"
    cpt_name = args.model_path.split("checkpoints/")[-1].replace(".pth", "")

    args.logits_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_segs/logits")
    args.segs_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_segs/seg_preds")
    args.segs_rgb_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_segs/seg_preds_rgb")

    os.makedirs(args.segs_dir, exist_ok=True)
    os.makedirs(args.segs_rgb_dir, exist_ok=True)
    os.makedirs(args.logits_dir, exist_ok=True)

    # test output
    if args.infer_set == "test":
        crf = "crf" if args.crf_post else "no_crf"
        args.test_segs_dir = os.path.join(
            base_dir,
            f"{args.infer_set}_{cpt_name}_segs_{crf}/results/VOC2012/Segmentation/comp6_test_cls/"
        )
        os.makedirs(args.test_segs_dir, exist_ok=True)
        args.data_folder = args.test_data_folder

    setup_logger(
        filename=os.path.join(
            base_dir,
            f"{args.infer_set}_{cpt_name}_segs/results.log"
        )
    )

    logging.info("args: %s", args)
    print(args)

    validate(args=args)
