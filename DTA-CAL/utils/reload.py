import torch
import torch.nn as nn
from collections import OrderedDict


def reload_cpt(cpt_path):
    replace_keys = ['attn.qkv.weight','attn.qkv.bias', 'attn.proj.weight', 'attn.proj.bias']
    excel_keys = ['attn.in_proj_weight','attn.in_proj_bias','attn.out_proj.weight','attn.out_proj.bias']
    trained_state_dict = torch.load(cpt_path,map_location='cpu')
    new_state_dict = OrderedDict()
    for k, v in trained_state_dict.items():
        k = k.replace('module.', '')
        for new, old in zip(excel_keys, replace_keys):
            if old in k and 'resblocks' in k:
                k = k.replace(old, new)
            new_state_dict[k] = v


    return new_state_dict

