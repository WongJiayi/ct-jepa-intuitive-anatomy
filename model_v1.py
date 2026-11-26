"""v1: dense voxel-patch tokens in, continuous-coordinate latent queries out.

v0 (point cloud) saw 16k of ~7M body voxels and a coord+HU linear probe beat it, so the
input side is now dense: a crop^3 cube at 1.5 mm is cut into patch^3 cells, each embedded
by a strided Conv3d. The output side keeps the point of the plan: the predictor is queried
at arbitrary continuous coordinates q, and the target at q is the target encoder's token
grid trilinearly interpolated at q (plan 4.3 v1).

Coordinates: mm relative to the body centroid / 300, then a random per-sample scale and
shift (train only). With tgt_aug='indep' the target encoder gets its own independent
scale/shift: otherwise an encoder that outputs mostly a function of its input coordinates is
perfectly predictable from the query coordinate q (pred loss -> 1e-4, RankMe looks healthy,
content-swap test shows the features follow position, not tissue).
"""
import copy

import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F

from model import Block, Fourier, Predictor, block_mask, gather

COORD_SCALE = 300.0
ENC = {'s': (384, 12, 6), 'b': (768, 12, 12), 'l': (1024, 24, 16)}   # ViT-S / B / L: dim, depth, heads


class VoxelEncoder(nn.Module):
    def __init__(self, patch=8, dim=384, depth=12, heads=6):
        super().__init__()
        self.embed = nn.Conv3d(1, dim, patch, stride=patch)
        self.pos = Fourier(dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.grad_ckpt = False                                    # activation checkpointing per block (large encoders)

    def tokens(self, vol):
        return self.embed(vol).flatten(2).transpose(1, 2)        # (B, g^3, D), C-order (x,y,z)

    def forward(self, tok, centers, return_pre=False):
        x = tok + self.pos(centers)
        for b in self.blocks:
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(b, x, use_reentrant=False)
            else:
                x = b(x)
        return (self.norm(x), x) if return_pre else self.norm(x)

    def forward_layers(self, tok, centers, layers=(4, 8, 12)):
        """Outputs after the given blocks (1-based), each layer-normed; last block uses self.norm."""
        x, out = tok + self.pos(centers), []
        for i, b in enumerate(self.blocks, 1):
            x = b(x)
            if i in layers:
                out.append(self.norm(x) if i == len(self.blocks) else F.layer_norm(x, x.shape[-1:]))
        return out


def to_coords(vox, centroid, spacing, scale=None, shift=None):
    """vox (B,N,3) voxel positions in the full volume -> normalized physical coords."""
    x = (vox - centroid[:, None]) * spacing[:, None] / COORD_SCALE
    if scale is not None:
        x = x * scale[:, None, None] + shift[:, None]
    return x


def sample_grid(grid, u):
    """grid (B,D,g,g,g) token grid, u (B,Q,3) positions in token units (token i center = i)."""
    g = torch.tensor(grid.shape[2:], device=u.device, dtype=u.dtype)
    n = 2 * u / (g - 1) - 1
    out = F.grid_sample(grid, n.flip(-1)[:, None, None], mode='bilinear',
                        padding_mode='border', align_corners=True)       # (B,D,1,1,Q)
    return out[:, :, 0, 0].transpose(1, 2)


class VoxelJEPA(nn.Module):
    def __init__(self, crop=128, patch=8, dim=384, depth=12, heads=6, pdim=256, pdepth=6, pheads=4,
                 mask_ratio=0.6, n_query=2048, vis_frac=0.2, mode='ema', stopgrad=True,
                 aug_scale=0.1, aug_shift=50.0, tgt_aug='indep', target='latent', query_mode='continuous',
                 pred_self_attn=False):
        super().__init__()
        self.crop, self.patch, self.g, self.dim = crop, patch, crop // patch, dim
        self.mask_ratio, self.n_query, self.vis_frac, self.mode = mask_ratio, n_query, vis_frac, mode
        self.stopgrad = stopgrad or mode == 'ema'
        self.aug_scale, self.aug_shift = aug_scale, aug_shift / COORD_SCALE
        self.tgt_aug, self.target = tgt_aug, target
        self.enc = VoxelEncoder(patch, dim, depth, heads)
        self.pred = Predictor(dim, pdim, pdepth, pheads, self_attn=pred_self_attn)
        self.query_mode = query_mode
        self.tgt = copy.deepcopy(self.enc).requires_grad_(False) if mode == 'ema' and target == 'latent' else None
        if target == 'hu':
            # H2 control: same architecture, masking and queries, but the predictor regresses
            # the (normalized) HU value at q instead of a latent
            self.pred.out = nn.Linear(pdim, 1)
        g = self.g
        ijk = torch.stack(torch.meshgrid(*[torch.arange(g)] * 3, indexing='ij'), -1).reshape(-1, 3)
        self.register_buffer('ijk', ijk.float(), persistent=False)          # (T,3) token grid index

    @torch.no_grad()
    def ema_update(self, m):
        for pt, pe in zip(self.tgt.parameters(), self.enc.parameters()):
            pt.mul_(m).add_(pe.detach(), alpha=1 - m)

    def token_vox(self, origin):
        """voxel position (full volume) of every token center, (B,T,3)."""
        return origin[:, None] + self.patch * (self.ijk[None] + 0.5) - 0.5

    def forward(self, vol, body, origin, centroid, spacing, n_blocks=4):
        B, p, T = vol.shape[0], self.patch, self.g ** 3
        def rand_aug():
            return (1 + (torch.rand(B, device=vol.device) * 2 - 1) * self.aug_scale,
                    (torch.rand(B, 3, device=vol.device) * 2 - 1) * self.aug_shift)
        scale, shift = rand_aug()
        centers = to_coords(self.token_vox(origin), centroid, spacing, scale, shift)
        t_centers = centers if self.tgt_aug == 'shared' else to_coords(self.token_vox(origin), centroid, spacing, *rand_aug())
        m_idx, v_idx = block_mask(centers, self.mask_ratio, n_blocks)

        # context pass MUST come before the no-grad target pass: autocast caches the bf16 casts
        # of the weights, and casts first made under no_grad carry no grad, so a shared encoder
        # run no-grad first silently stops training every Linear/Conv (only LayerNorms learn)
        ctx, ctx_pre = self.enc(gather(self.enc.tokens(vol), v_idx), gather(centers, v_idx), return_pre=True)

        if self.target == 'latent':
            tenc = self.tgt if self.mode == 'ema' else self.enc
            with torch.set_grad_enabled(torch.is_grad_enabled() and not self.stopgrad):
                z_full = tenc(tenc.tokens(vol), t_centers)                  # (B,T,D)
            tgrid = F.layer_norm(z_full, (self.dim,)).transpose(1, 2).reshape(B, self.dim, *[self.g] * 3)
        else:
            z_full = ctx.detach()                                          # for health logging only

        # queries: continuous positions inside masked (80%) / visible (20%) cells,
        # cells drawn in proportion to their body fraction
        with torch.no_grad():
            bf = F.avg_pool3d(body[:, None].float(), p).flatten(1) + 1e-3   # (B,T)
            nv = int(round(self.vis_frac * self.n_query))
            cm = gather(m_idx, torch.multinomial(gather(bf, m_idx), self.n_query - nv, replacement=True))
            cv = gather(v_idx, torch.multinomial(gather(bf, v_idx), nv, replacement=True))
            cell = torch.cat([cm, cv], 1)
            # 'continuous': uniform inside the cell, target = trilinear interpolation of the grid;
            # 'center': the cell centre, target = that token exactly (no smoothing of the target)
            jitter = torch.rand(B, self.n_query, 3, device=vol.device) * p if self.query_mode == 'continuous' \
                else torch.full((B, self.n_query, 3), p / 2, device=vol.device)
            q_rel = p * gather(self.ijk[None].expand(B, -1, -1), cell) + jitter - 0.5   # voxel pos in crop
            q = to_coords(origin[:, None] + q_rel, centroid, spacing, scale, shift)
            if self.target == 'latent':
                target = sample_grid(tgrid.float(), (q_rel + 0.5) / p - 0.5)
            else:
                n = (2 * (q_rel + 0.5) / self.crop - 1).flip(-1)[:, None, None]      # voxel -> [-1,1]
                target = F.grid_sample(vol.float(), n, mode='bilinear', padding_mode='border',
                                       align_corners=False)[:, :, 0, 0].transpose(1, 2)  # (B,Q,1)
        pred = self.pred(ctx, gather(centers, v_idx), q)
        loss = F.smooth_l1_loss(pred.float(), target)
        return {'loss': loss, 'z_full': z_full, 'ctx': ctx, 'ctx_pre': ctx_pre, 'v_idx': v_idx}
