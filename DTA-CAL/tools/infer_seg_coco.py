import argparse
import os
import sys
import logging
sys.path.append("./")

from collections import OrderedDict
import imageio.v2 as imageio
import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from datasets import coco
from model.model_excel import ExCEL_model
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils import evaluate, imutils
from utils.dcrf import DenseCRF
from utils.pyutils import format_tabs_multi_metircs, setup_logger, convert_test_seg2RGB
from utils.reload import reload_cpt

parser = argparse.ArgumentParser()
parser.add_argument("--model_path", default="./checkpoints/coco/model_iter_100000.pth", type=str, help="model_path")
parser.add_argument("--model", default="ExCEL_ViT-B/16", type=str, help="custom clip")
parser.add_argument("--dataset_name", default="ms_coco", type=str, help="custom clip")
parser.add_argument("--attr_json", default="./attributes_text/descriptors_ms_coco_gpt4.0_cluster_a_photo_of4.json", type=str, help="custom clip")
parser.add_argument("--num_attri", default=224, type=int, help="number of attribution tokens")
parser.add_argument("--embedding_dim", default=256, type=int, help="number of attribution tokens")
parser.add_argument("--in_channels", default=768, type=int, help="number of attribution tokens")

# Main-module ablation; must match the checkpoint architecture.
parser.add_argument("--use_tpe", default=1, type=int,
                    help="1: static TSE plus optional AAR; 0: raw CLIP class text")
parser.add_argument("--use_lac", default=1, type=int,
                    help="1: HLA/LAC path; 0: original fixed SegFormer fusion")
parser.add_argument("--crf_post", default=True, type=lambda x: x.lower() in ["true", "1", "yes"], help="take cam as seg")
parser.add_argument("--resize_size", default=320, type=int, help="resize the long side")
parser.add_argument("--scales", default=[0.7, 1.0, 1.2, 1.5], help="multi_scales for seg")
# parser.add_argument("--scales", default=[0.7, 1.0, 1.1, 1.2, 1.5], help="multi_scales for seg")

#! TO DO
## infer valset or testset: The test datafolder is different from valtrain folder
parser.add_argument("--infer_set", default="val", type=str, help="infer_set")
parser.add_argument("--data_folder", default='./data/COCO/', type=str, help="dataset folder")
parser.add_argument("--pooling", default="gmp", type=str, help="pooling method")
parser.add_argument("--list_folder", default='datasets/coco', type=str, help="train/val/test list file")
parser.add_argument("--pretrained", default=True, type=bool, help="use imagenet pretrained weights")
parser.add_argument("--num_classes", default=81, type=int, help="number of classes")
parser.add_argument("--ignore_index", default=255, type=int, help="random index")

# AAR
parser.add_argument("--use_aar", action="store_true", help="enable adaptive attribute routing")
parser.add_argument("--aar_topk", default=16, type=int, help="top-k routed attributes")
parser.add_argument("--aar_tau", default=1.0, type=float, help="temperature for AAR")
parser.add_argument("--aar_lambda", default=1.0, type=float, help="attribute residual weight")

# VCM
parser.add_argument("--hybrid_gate", default=0.2, type=float, help="qk-vs-svc fusion gate")
parser.add_argument("--svc_wq", default=0.3333333333, type=float, help="weight of q-q branch")
parser.add_argument("--svc_wk", default=0.3333333333, type=float, help="weight of k-k branch")
parser.add_argument("--svc_wv", default=0.3333333333, type=float, help="weight of v-v branch")
parser.add_argument("--patch_only_hybrid", default=1, type=int, help="1: patch-patch only; 0: all tokens")
parser.add_argument("--lvc_beta", default=1.0, type=float, help="beta for LVC bias")
parser.add_argument("--lvc_gamma", default=3.0, type=float, help="gamma for LVC bias")
parser.add_argument("--use_hybrid", default=1, type=int, help="1: use VCM; 0: original CLIP attention")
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
    for module in model.modules():
        if hasattr(module, "set_hybrid_config"):
            module.set_hybrid_config(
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

def _validate(model=None, data_loader=None, args=None):

    model.eval()

    with torch.no_grad(), torch.cuda.device(0):
        model.cuda()

        gts, seg_pred = [], []

        for idx, data in tqdm(enumerate(data_loader), total=len(data_loader), ncols=100, ascii=" >="):

            name, inputs, labels, cls_label = data

            inputs = inputs.cuda()
            labels = labels.cuda()
            cls_label = cls_label.cuda()
            _, _, h, w = inputs.shape
            h = int(0.2 * h)
            w = int(0.2 * w)
            seg_list = []

            _h, _w = args.resize_size, args.resize_size
            _inputs  = F.interpolate(inputs, size=[_h,_w], mode='bilinear', align_corners=False)
            inputs_cat = torch.cat([_inputs, _inputs.flip(-1)], dim=0)
            segs = model(inputs_cat,)[0]

            segs = F.interpolate(segs, size=(h,w), mode='bilinear', align_corners=False)
            seg = (segs[:1,...] + segs[1:,...].flip(-1))/2
            seg_list.append(seg)
            for sc in args.scales:
                if sc != 1.0:
                    _h, _w = int(args.resize_size*sc), int(args.resize_size*sc)
                    _inputs  = F.interpolate(inputs, size=[_h,_w], mode='bilinear', align_corners=False)
                    inputs_cat = torch.cat([_inputs, _inputs.flip(-1)], dim=0)
                    segs = model(inputs_cat,)[0]
                    segs = F.interpolate(segs, size=(h,w), mode='bilinear', align_corners=False)
                    seg = (segs[:1,...] + segs[1:,...].flip(-1))/2
                    seg_list.append(seg)

            segs = torch.mean(torch.stack(seg_list, dim=0), dim=0)
            resized_segs = F.interpolate(segs, size=labels.shape[1:], mode='bilinear', align_corners=False)
            seg_pred += list(torch.argmax(resized_segs, dim=1).cpu().numpy().astype(np.int16))
            gts += list(labels.cpu().numpy().astype(np.int16))

            if args.crf_post:
                np.save(args.logits_dir + "/" + name[0] + '.npy', {"msc_seg":segs.cpu().numpy()})

    seg_score = evaluate.scores(gts, seg_pred, num_classes=args.num_classes)
    logging.info('raw_seg_score:')
    metrics_tab = format_tabs_multi_metircs([seg_score], ["confusion","precision","recall",'iou'], cat_list=coco.class_list)
    logging.info("\n"+metrics_tab)
    
    return seg_score

def crf_proc():
    print("crf post-processing...")

    txt_name = os.path.join(args.list_folder, args.infer_set) + '.txt'
    with open(txt_name) as f:
        name_list = [x for x in f.read().split('\n') if x]


    images_path = os.path.join(args.data_folder, f'JPEGImages/{args.infer_set}',)
    labels_path = os.path.join(args.data_folder, f'SegmentationClass/{args.infer_set}')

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

        logit_name = args.logits_dir + "/" + name[13:] + ".npy"

        logit = np.load(logit_name, allow_pickle=True).item()
        logit = logit['msc_seg']

        image_name = os.path.join(images_path, name + ".jpg")
        image = imageio.imread(image_name).astype(np.float32)


        if len(image.shape)<3:
            image = np.stack((image, image, image), axis=-1)

        label_name = os.path.join(labels_path, name[13:] + ".png")
        if "test" in args.infer_set:
            label = image[:,:,0]
        else:
            label = imageio.imread(label_name)

        H, W, _ = image.shape
        logit = torch.FloatTensor(logit)#[None, ...]
        logit = F.interpolate(logit, size=(H, W), mode="bilinear", align_corners=False)
        prob = F.softmax(logit, dim=1)[0].numpy()
        image = image.astype(np.uint8)
        
        prob = post_processor(image, prob)
        pred = np.argmax(prob, axis=0)

        imageio.imsave(args.segs_dir + "/" + name + ".png", np.squeeze(pred).astype(np.uint8))
        imageio.imsave(args.segs_rgb_dir + "/" + name + ".png", imutils.encode_cmap(np.squeeze(pred)).astype(np.uint8))
    
        if args.infer_set == 'test':
            convert_test_seg2RGB(np.squeeze(pred).astype(np.uint8),args.test_segs_dir + "/" + name + ".png")
        
        return pred, label
    
    n_jobs = int(os.cpu_count() * 0.6)
    results = joblib.Parallel(n_jobs=n_jobs, verbose=10, pre_dispatch="all")([joblib.delayed(_job)(i) for i in range(len(name_list))])

    preds, gts = zip(*results)

    crf_score = evaluate.scores(gts, preds, num_classes=args.num_classes)
    logging.info('crf_seg_score:')
    metrics_tab_crf = format_tabs_multi_metircs([crf_score], ["confusion","precision","recall",'iou'], cat_list=coco.class_list)
    logging.info("\n"+ metrics_tab_crf)

    return crf_score

def validate(args=None):

    val_dataset = coco.CocoSegDataset(
        root_dir=args.data_folder,
        name_list_dir=args.list_folder,
        split=args.infer_set,
        stage=args.infer_set,
        aug=False,
        ignore_index=args.ignore_index,
        num_classes=args.num_classes,
    )

    val_loader = DataLoader(val_dataset,
                            batch_size=1,
                            shuffle=False,
                            num_workers=8,
                            pin_memory=False,
                            drop_last=False)

    model = ExCEL_model(
                        clip_model=args.model, embedding_dim=args.embedding_dim, in_channels=args.in_channels, \
                        dataset_name=args.dataset_name, \
                        num_classes=args.num_classes, num_atrr_clusters=args.num_attri, json_file=args.attr_json,\
                        img_size=args.resize_size, mode=args.infer_set, device='cuda',
                        use_tpe=args.use_tpe, use_lac=args.use_lac,
                        use_aar=args.use_aar, aar_topk=args.aar_topk,
                        aar_tau=args.aar_tau, aar_lambda=args.aar_lambda)

    configured_blocks = configure_hybrid_attention(model, args)
    logging.info(
        "Infer COCO Config | TPE=%s | AAR=%s | VCM=%s | LAC=%s | LVC=%s | configured_blocks=%d",
        bool(args.use_tpe),
        bool(args.use_aar),
        bool(args.use_hybrid),
        bool(args.use_lac),
        bool(args.use_lvc),
        configured_blocks,
    )

    if bool(args.use_hybrid) and configured_blocks == 0:
        raise RuntimeError(
            "use_hybrid=True, but no module with set_hybrid_config() was found. "
            "This inference is not running the custom VCM model."
        )

    model.cuda()
    trained_state_dict = torch.load(args.model_path,map_location='cpu')
    new_state_dict = OrderedDict()
    for k, v in trained_state_dict.items():
        k = k.replace('module.', '')
        # new_state_dict[k] = v
        if 'encoder.visual.positional_embedding' not in k:
            new_state_dict[k] = v

    model.load_state_dict(state_dict=new_state_dict, strict=False)
    model.eval()

    seg_score = _validate(model=model, data_loader=val_loader, args=args)
    torch.cuda.empty_cache()

    if args.crf_post:
        crf_score = crf_proc()
    
    return True

if __name__ == "__main__":

    args = normalize_ablation_args(parser.parse_args())

    base_dir = args.model_path.split("checkpoints/")[0] + f'/{args.infer_set}/'
    cpt_name = args.model_path.split("checkpoints/")[-1].replace('.pth','')
    args.logits_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_segs/logits")
    args.segs_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_segs/seg_preds")
    args.segs_rgb_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_segs/seg_preds_rgb")

    os.makedirs(args.segs_dir, exist_ok=True)
    os.makedirs(args.segs_rgb_dir, exist_ok=True)
    os.makedirs(args.logits_dir, exist_ok=True)

    ### for test 
    if args.infer_set == 'test':
        args.test_segs_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_segs/results/VOC2012/Segmentation/comp6_test_cls/")
        os.makedirs(args.test_segs_dir, exist_ok=True)
        args.data_folder = args.test_data_folder
    
    setup_logger(filename=os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_segs/results.log"))
    print(args)
    validate(args=args)
