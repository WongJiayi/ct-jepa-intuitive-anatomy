"""Point-JEPA for CT point clouds (v0: targets at masked patch centers).

Tokenizer: FPS centers + kNN groups -> mini-PointNet (Point-MAE style), Fourier position of
the center. Context encoder sees only visible tokens (3D block masking). Predictor is a
narrow cross-attention decoder: query = Fourier(q) + mask token, keys/values = context
tokens, so cost is linear in the number of queries. Collapse is prevented either by an EMA
target encoder (mode='ema') or by SIGReg on the context embeddings (mode='sigreg').
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

REL_SCALE = 0.1   # kNN offsets are ~0.02-0.07 in normalized coords (300 mm); bring to O(1)


# ---------------------------------------------------------------- point ops (pure torch)
@torch.no_grad()
def fps(xyz, G):
    B, N, _ = xyz.shape
    ar = torch.arange(B, device=xyz.device)
    idx = torch.empty(B, G, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), float('inf'), device=xyz.device)
    far = torch.randint(0, N, (B,), device=xyz.device)
    for i in range(G):
        idx[:, i] = far
        dist = torch.minimum(dist, (xyz - xyz[ar, far][:, None]).square().sum(-1))
        far = dist.argmax(-1)
    return idx


def gather(x, idx):
    """x (B,N,...), idx (B,M) or (B,M,k) -> (B,M,...) or (B,M,k,...)."""
    ar = torch.arange(x.shape[0], device=x.device).view(-1, *([1] * (idx.dim() - 1)))
    return x[ar, idx]


@torch.no_grad()
def group(xyz, hu, G, k):
    centers = gather(xyz, fps(xyz, G))
    nn_idx = torch.cdist(centers, xyz).topk(k, largest=False).indices
    rel = (gather(xyz, nn_idx) - centers[:, :, None]) / REL_SCALE
    return centers, torch.cat([rel, gather(hu[..., None], nn_idx)], -1)   # (B,G,3), (B,G,k,4)


@torch.no_grad()
def block_mask(centers, ratio, n_blocks):
    """Union of n_blocks spheres around random seed tokens, trimmed to exactly ratio*G."""
    B, G, _ = centers.shape
    M = int(round(ratio * G))
    seeds = gather(centers, torch.randint(0, G, (B, n_blocks), device=centers.device))
    order = torch.cdist(centers, seeds).min(-1).values.argsort(-1)
    return order[:, :M], order[:, M:]


# ---------------------------------------------------------------- modules
class Fourier(nn.Module):
    def __init__(self, dim, n_freq=10):
        super().__init__()
        self.register_buffer('freq', (2.0 ** torch.arange(n_freq)) * math.pi)
        self.mlp = nn.Sequential(nn.Linear(3 + 6 * n_freq, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, x):
        a = (x[..., None] * self.freq).flatten(-2)
        return self.mlp(torch.cat([x, a.sin(), a.cos()], -1))


class PatchEmbed(nn.Module):
    def __init__(self, dim, in_ch=4):
        super().__init__()
        self.f1 = nn.Sequential(nn.Conv1d(in_ch, 128, 1), nn.BatchNorm1d(128), nn.ReLU(True),
                                nn.Conv1d(128, 256, 1))
        self.f2 = nn.Sequential(nn.Conv1d(512, 512, 1), nn.BatchNorm1d(512), nn.ReLU(True),
                                nn.Conv1d(512, dim, 1))

    def forward(self, g):
        B, G, k, C = g.shape
        f = self.f1(g.reshape(B * G, k, C).transpose(1, 2))
        f = torch.cat([f.max(-1, keepdim=True).values.expand(-1, -1, k), f], 1)
        return self.f2(f).max(-1).values.reshape(B, G, -1)


class Attn(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.q, self.kv, self.o = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)

    def forward(self, x, ctx):
        B, N, D = x.shape
        q = self.q(x).view(B, N, self.h, -1).transpose(1, 2)
        k, v = self.kv(ctx).view(B, ctx.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.o(o.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, dim, heads, cross=False, mlp_ratio=4):
        super().__init__()
        self.cross = cross
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.nc = nn.LayerNorm(dim) if cross else None
        self.attn = Attn(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim))

    def forward(self, x, ctx=None):
        h = self.n1(x)
        x = x + self.attn(h, self.nc(ctx) if self.cross else h)
        return x + self.mlp(self.n2(x))


class Encoder(nn.Module):
    def __init__(self, dim=384, depth=12, heads=6):
        super().__init__()
        self.embed, self.pos = PatchEmbed(dim), Fourier(dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)

    def forward(self, groups, centers):
        x = self.embed(groups) + self.pos(centers)
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


class Predictor(nn.Module):
    """Queries cross-attend to the context. self_attn=True adds self-attention among the
    queries before each cross-attention (closer to the I-JEPA predictor, where mask tokens
    see each other); cost is quadratic in the number of queries."""
    def __init__(self, dim=384, pdim=256, depth=6, heads=4, self_attn=False):
        super().__init__()
        self.ctx_proj, self.ctx_pos, self.q_pos = nn.Linear(dim, pdim), Fourier(pdim), Fourier(pdim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, pdim) * 0.02)
        self.blocks = nn.ModuleList(Block(pdim, heads, cross=True) for _ in range(depth))
        self.sa = nn.ModuleList(Block(pdim, heads) for _ in range(depth)) if self_attn else None
        self.norm, self.out = nn.LayerNorm(pdim), nn.Linear(pdim, dim)

    def forward(self, ctx, c_ctx, c_q):
        kv = self.ctx_proj(ctx) + self.ctx_pos(c_ctx)
        x = self.q_pos(c_q) + self.mask_token
        for i, b in enumerate(self.blocks):
            if self.sa is not None:
                x = self.sa[i](x)
            x = b(x, kv)
        return self.out(self.norm(x))


def sigreg(z, n_proj=256, n_t=17, n_scale=False, standardize=False):
    """LeJEPA SIGReg: Epps-Pulley test of random 1D projections against N(0,1).
    n_scale=True multiplies by N as in LeJEPA (with 4096 tokens that is ~1e4x the gradient
    of the prediction loss). standardize=True z-scores each dim first, so the test only sees
    correlation structure: after a LayerNorm every random projection has variance ~1 even
    when the features are low-rank, which makes the plain test nearly blind to collapse."""
    z = z.float()
    if standardize:
        z = (z - z.mean(0)) / (z.std(0) + 1e-4)
    A = torch.randn(z.shape[1], n_proj, device=z.device)
    A = A / A.norm(dim=0, keepdim=True)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    phi = torch.exp(-0.5 * t ** 2)
    xt = (z @ A)[..., None] * t
    err = ((xt.cos().mean(0) - phi) ** 2 + xt.sin().mean(0) ** 2) * phi
    stat = torch.trapz(err, t, dim=-1)
    return (stat * z.shape[0]).mean() if n_scale else stat.mean()


@torch.no_grad()
def health(z):
    """z (N,D) token embeddings -> mean per-dim std, frac of dims with std<1e-2, RankMe."""
    z = z.float()
    std = z.std(0)
    def rankme(x):
        s = torch.linalg.svdvals(x)
        p = s / s.sum() + 1e-7
        return torch.exp(-(p * p.log()).sum()).item()
    return {'std': std.mean().item(), 'dead_dims': (std < 1e-2).float().mean().item(),
            'rankme': rankme(z), 'rankme_c': rankme(z - z.mean(0))}


def cov_penalty(z):
    """VICReg covariance term: squared off-diagonal covariance, summed, / D."""
    z = z.float()
    z = z - z.mean(0)
    c = z.T @ z / (len(z) - 1)
    off = c - torch.diag(torch.diag(c))
    return off.pow(2).sum() / z.shape[1]


class PointJEPA(nn.Module):
    def __init__(self, G=512, k=32, dim=384, depth=12, heads=6, pdim=256, pdepth=6, pheads=4,
                 mask_ratio=0.6, vis_query=0.25, mode='ema', stopgrad=True):
        super().__init__()
        self.G, self.k, self.dim = G, k, dim
        self.mask_ratio, self.vis_query, self.mode = mask_ratio, vis_query, mode
        self.stopgrad = stopgrad or mode == 'ema'
        self.enc = Encoder(dim, depth, heads)
        self.pred = Predictor(dim, pdim, pdepth, pheads)
        self.tgt = copy.deepcopy(self.enc).requires_grad_(False) if mode == 'ema' else None

    @torch.no_grad()
    def ema_update(self, m):
        for pt, pe in zip(self.tgt.parameters(), self.enc.parameters()):
            pt.mul_(m).add_(pe.detach(), alpha=1 - m)
        for bt, be in zip(self.tgt.buffers(), self.enc.buffers()):
            bt.copy_(be)

    def forward(self, xyz, hu, n_blocks=4):
        centers, groups = group(xyz, hu, self.G, self.k)
        m_idx, v_idx = block_mask(centers, self.mask_ratio, n_blocks)

        tenc = self.tgt if self.mode == 'ema' else self.enc
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.stopgrad):
            z_full = tenc(groups, centers)                       # (B,G,D)
        target = F.layer_norm(z_full, (self.dim,))

        ctx = self.enc(gather(groups, v_idx), gather(centers, v_idx))
        # ~80% of queries on masked tokens, ~20% on visible ones (plan 4.4)
        nv = int(round(self.vis_query * m_idx.shape[1]))
        vq = v_idx[:, torch.randperm(v_idx.shape[1], device=v_idx.device)[:nv]]
        q_idx = torch.cat([m_idx, vq], 1)
        pred = self.pred(ctx, gather(centers, v_idx), gather(centers, q_idx))
        loss = F.smooth_l1_loss(pred.float(), gather(target, q_idx).float())
        return {'loss': loss, 'z_full': z_full, 'ctx': ctx}
