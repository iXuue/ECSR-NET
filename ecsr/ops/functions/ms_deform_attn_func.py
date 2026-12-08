# ------------------------------------------------------------------------------------------------
# Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------------------------------
# Modified from https://github.com/chengdazhi/Deformable-Convolution-V2-PyTorch/tree/pytorch_1.0.0
# ------------------------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import torch
import torch.nn.functional as F
from torch.autograd import Function
from torch.autograd.function import once_differentiable

import os
import sys

# 预先设置环境变量，确保能找到 PyTorch 库
try:
    import torch
    torch_path = os.path.dirname(torch.__file__)
    lib_path = os.path.join(torch_path, 'lib')
    if os.path.exists(lib_path):
        current_ld_path = os.environ.get('LD_LIBRARY_PATH', '')
        if lib_path not in current_ld_path:
            os.environ['LD_LIBRARY_PATH'] = lib_path + ':' + current_ld_path
except:
    pass

# 添加 ops 目录到路径
ops_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ops_dir not in sys.path:
    sys.path.insert(0, ops_dir)

# 尝试导入 MSDA 模块
MSDA = None
_import_attempted = False

def _import_msda():
    """延迟导入 MSDA 模块，确保环境变量已设置"""
    global MSDA, _import_attempted
    if _import_attempted:
        return MSDA
    
    _import_attempted = True
    
    try:
        # 首先尝试标准导入
        import MultiScaleDeformableAttention as MSDA
        return MSDA
    except ImportError as e:
        import_error_msg = str(e)
    except Exception as e:
        import_error_msg = str(e)
    
    # 如果标准导入失败，尝试从 .so 文件加载
    import importlib.util
    import glob
    
    # 尝试匹配当前 Python 版本的 .so 文件
    current_version_so = os.path.join(ops_dir, 'MultiScaleDeformableAttention.cpython-{}{}-x86_64-linux-gnu.so'.format(
        sys.version_info.major, sys.version_info.minor))
    
    # 查找所有可用的 .so 文件
    all_so_files = glob.glob(os.path.join(ops_dir, 'MultiScaleDeformableAttention*.so'))
    
    # 优先尝试当前版本的 .so 文件
    so_file = None
    if os.path.exists(current_version_so):
        so_file = current_version_so
    elif all_so_files:
        # 如果当前版本的 .so 不存在，尝试使用其他版本的 .so（可能不兼容）
        so_file = all_so_files[0]
        print(f"Warning: Python {sys.version_info.major}.{sys.version_info.minor} environment detected, but found .so file for different Python version: {os.path.basename(so_file)}")
        print(f"Please recompile the extension in Python {sys.version_info.major}.{sys.version_info.minor} environment:")
        print(f"  cd {ops_dir}")
        print(f"  python setup.py build_ext --inplace")
    
    if so_file and os.path.exists(so_file):
        try:
            spec = importlib.util.spec_from_file_location("MultiScaleDeformableAttention", so_file)
            if spec and spec.loader:
                MSDA = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(MSDA)
                return MSDA
        except Exception as e:
            print(f"Failed to load .so file {so_file}: {e}")
            if so_file != current_version_so:
                print(f"Python version mismatch detected. Current: {sys.version_info.major}.{sys.version_info.minor}, .so file: {os.path.basename(so_file)}")
    
    # 如果所有导入都失败
    MSDA = None
    if not all_so_files:
        print(f"Error: No MultiScaleDeformableAttention*.so file found in {ops_dir}")
        print(f"Please compile the extension:")
        print(f"  cd {ops_dir}")
        print(f"  python setup.py build_ext --inplace")
    return None

# 立即尝试导入
MSDA = _import_msda()

if MSDA is None:
    print("Warning: MultiScaleDeformableAttention module not found. Deformable attention will not work.")

class MSDeformAttnFunction(Function):
    @staticmethod
    def forward(ctx, value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights, im2col_step):
        # sampling_locations:(...,2), the first item of last dim means x axis corresponding to w, and second item of the last dim means y, corresponding to h.
        global MSDA
        # 如果 MSDA 为 None，尝试重新导入
        if MSDA is None:
            MSDA = _import_msda()
        if MSDA is None:
            import sys
            error_msg = (
                f"\n{'='*80}\n"
                f"ERROR: MultiScaleDeformableAttention module is not available.\n"
                f"Current Python version: {sys.version_info.major}.{sys.version_info.minor}\n"
                f"Please compile the ops extension in your current Python environment:\n"
                f"\n"
                f"  cd {ops_dir}\n"
                f"  python setup.py build_ext --inplace\n"
                f"\n"
                f"This will create a .so file compatible with Python {sys.version_info.major}.{sys.version_info.minor}\n"
                f"{'='*80}\n"
            )
            raise RuntimeError(error_msg)
        ctx.im2col_step = im2col_step
        output = MSDA.ms_deform_attn_forward(
            value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights, ctx.im2col_step)
        ctx.save_for_backward(value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        global MSDA
        # 如果 MSDA 为 None，尝试重新导入
        if MSDA is None:
            MSDA = _import_msda()
        if MSDA is None:
            import sys
            error_msg = (
                f"\n{'='*80}\n"
                f"ERROR: MultiScaleDeformableAttention module is not available.\n"
                f"Current Python version: {sys.version_info.major}.{sys.version_info.minor}\n"
                f"Please compile the ops extension in your current Python environment:\n"
                f"\n"
                f"  cd {ops_dir}\n"
                f"  python setup.py build_ext --inplace\n"
                f"\n"
                f"This will create a .so file compatible with Python {sys.version_info.major}.{sys.version_info.minor}\n"
                f"{'='*80}\n"
            )
            raise RuntimeError(error_msg)
        value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights = ctx.saved_tensors
        grad_value, grad_sampling_loc, grad_attn_weight = \
            MSDA.ms_deform_attn_backward(
                value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights, grad_output, ctx.im2col_step)

        return grad_value, None, None, grad_sampling_loc, grad_attn_weight, None


def ms_deform_attn_core_pytorch(value, value_spatial_shapes, sampling_locations, attention_weights, return_value=False):
    # for debug and test only,
    # need to use cuda version instead
    N_, S_, M_, D_ = value.shape    # N_: batch size , S_: \sum_H*W, M_ : head number, D_: feature dim of each head

    _, Lq_, M_, L_, P_, _ = sampling_locations.shape  # Lq_: \sum H*W, L_: multi-scale number, P_: number of sampled key points

    value_list = value.split([H_ * W_ for H_, W_ in value_spatial_shapes], dim=1)
    sampling_grids = 2 * sampling_locations - 1 # convert value from range[0,1] to [-1, 1]
    sampling_value_list = []
    for lid_, (H_, W_) in enumerate(value_spatial_shapes):
        # N_, H_*W_, M_, D_ -> N_, H_*W_, M_*D_ -> N_, M_*D_, H_*W_ -> N_*M_, D_, H_, W_
        value_l_ = value_list[lid_].flatten(2).transpose(1, 2).reshape(N_*M_, D_, H_, W_)
        # N_, Lq_, M_, P_, 2 -> N_, M_, Lq_, P_, 2 -> N_*M_, Lq_, P_, 2
        sampling_grid_l_ = sampling_grids[:, :, :, lid_].transpose(1, 2).flatten(0, 1)
        # sampling_grid_l_: (...,2), the first item of last dim means x axis corresponding to w, and second item of the last dim means y, corresponding to h.
        # N_*M_, D_, Lq_, P_
        sampling_value_l_ = F.grid_sample(value_l_, sampling_grid_l_,
                                          mode='bilinear', padding_mode='border', align_corners=False)
        sampling_value_list.append(sampling_value_l_)
    # (N_, Lq_, M_, L_, P_) -> (N_, M_, Lq_, L_, P_) -> (N_, M_, 1, Lq_, L_*P_)
    attention_weights = attention_weights.transpose(1, 2).reshape(N_*M_, 1, Lq_, L_*P_)

    if return_value:
        return torch.stack(sampling_value_list, dim=-2)
    #(N_ * M_, D_, Lq_, L_* P_) * (N_*M_, 1, Lq_, L_*P_) --> (N_*M_, D_, Lq_)
    output = (torch.stack(sampling_value_list, dim=-2).flatten(-2) * attention_weights).sum(-1).view(N_, M_*D_, Lq_)
    return output.transpose(1, 2).contiguous()
