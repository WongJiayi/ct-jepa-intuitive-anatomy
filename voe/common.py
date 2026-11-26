"""Shared helpers for the VoE (violation-of-expectation) pilot: CTTok token <-> nii geometry.

mp4 world (what the atlas tokens / refiner use): vol[d, h, w] =
  resize_inplane( np.transpose(nii, (2, 1, 0))[:, :, ::-1] )[s:s+256],  depth centre-crop of 256
pixel u8 = (clip(HU, -1000, 1000) + 1000) / 2000 * 255     (checked against GT tokens below)
token grid (16,16,16): token (i,j,k) = 16^3 block at mp4 (d,h,w) = (16i.., 16j.., 16k..).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 1)))
import paths as P
import csv, json, os
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = P.CTRATE_ROOT
TOK = os.path.join(P.DATA, 'CT-RATE_m32_tokens_train')
ATLAS = os.path.join(P.DATA, 'atlas_codebook/codebook_250k.bin')
CB, BS = 262144, 16
_atlas = None


def atlas():
    global _atlas
    if _atlas is None:
        _atlas = np.memmap(ATLAS, dtype=np.uint8, mode='r').reshape(CB, BS, BS, BS)
    return _atlas


def toks2vol(t):
    b = np.asarray(atlas()[np.asarray(t).reshape(-1)], np.uint8).reshape(16, 16, 16, BS, BS, BS)
    return b.transpose(0, 3, 1, 4, 2, 5).reshape(256, 256, 256)


def paths(name):
    split = name.split('_')[0]; pat = '_'.join(name.split('_')[:2]); scan = '_'.join(name.split('_')[:3])
    ct = f'{ROOT}/{split}_fixed/{pat}/{scan}/{name}.nii.gz'
    return ct, ct.replace(f'{ROOT}/', f'{ROOT}/ts_seg/ts_total/')


def depth_crop(D):
    mid = D // 2; s = max(0, mid - 128); e = min(D, s + 256); s = max(0, e - 256)
    return s


def nii_to_mp4(arr, order):
    """raw nii array (X,Y,Z) -> mp4 world (256,256,256); order 'linear' for CT, 'nearest' for labels."""
    X, Y, Z = arr.shape
    s = depth_crop(Z)
    v = np.transpose(arr, (2, 1, 0))[:, :, ::-1][s:s + 256]            # (256, Y, X)
    t = torch.from_numpy(np.ascontiguousarray(v).astype(np.float32))[:, None]
    t = F.interpolate(t, size=(256, 256), mode='bilinear' if order == 'linear' else 'nearest',
                      **({'align_corners': False} if order == 'linear' else {}))
    return t[:, 0].numpy(), s


def hu_to_u8(hu):
    return np.clip(np.rint((np.clip(hu, -1000, 1000) + 1000) / 2000 * 255), 0, 255).astype(np.uint8)


def u8_to_hu(u8):
    return u8.astype(np.float32) / 255 * 2000 - 1000


def mp4_to_nii(vol, ref_affine, XYZ, s):
    """mp4-world (256,256,256) -> array (256,256,256) in the nii axis order + affine of that grid."""
    X, Y, Z = XYZ
    arr = np.ascontiguousarray(vol[:, :, ::-1].transpose(2, 1, 0))       # (x', y', z') = (255-w, h, d)
    S = np.diag([X / 256, Y / 256, 1.0, 1.0])
    S[:3, 3] = [0.5 * X / 256 - 0.5, 0.5 * Y / 256 - 0.5, s]            # new index -> old index
    return arr, ref_affine @ S


def block_labels(seg_mp4):
    """majority TotalSegmentator label per 16^3 block -> (16,16,16) uint8 (0 = none)."""
    b = seg_mp4.reshape(16, 16, 16, 16, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(16, 16, 16, -1).astype(np.int64)
    out = np.zeros((16, 16, 16), np.uint8)
    for idx in np.ndindex(16, 16, 16):
        c = np.bincount(b[idx], minlength=118)
        out[idx] = c.argmax()
    return out
