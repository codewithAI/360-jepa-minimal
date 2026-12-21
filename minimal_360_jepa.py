"""
360°-JEPA: Latent Prediction Is All You Need (arXiv:2612.22573)
Paper-Exact Minimal PyTorch Reference Implementation (~90 lines core logic)

Official training code has not yet been released by the authors.
This minimal reference implements Equations (1)-(6) and Section 5.1 specs:
  - Student: rotated 256x512 ERP -> 16x32 = 512 patches (256 visible C, 256 masked M)
  - Predictor: width-384 transformer predicting all 512 sites (C U M) -> [B, 512, D]
  - Momentum Teacher: canonical upright 384x768 ERP -> 24x48 = 1152 tokens -> Z_T [B, D, 24, 48]
  - Physical Ray Transport: u_T = R_T^T @ R_S @ u_S on S^2 + seam-wrapped bilinear sampling (Eq. 1-3)
  - Solid-Angle Quadrature Loss: w_i = cos(phi_i), L = D(M) + 0.5 * D(C) with L1 regression (Eq. 5-6)
"""
from __future__ import annotations
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def erp_patch_rays(h_patches: int, w_patches: int, device: torch.device | str = "cpu"):
    """Eq. (2) inverse: map (H_p, W_p) ERP patch centers to unit rays u in S^2 and weights w = cos(phi)."""
    ys = (torch.arange(h_patches, device=device, dtype=torch.float32) + 0.5) / h_patches  # [H_p] in (0, 1)
    xs = (torch.arange(w_patches, device=device, dtype=torch.float32) + 0.5) / w_patches  # [W_p] in (0, 1)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    lam = 2.0 * math.pi * (grid_x - 0.5)          # longitude lambda in (-pi, pi)
    phi = math.pi * (0.5 - grid_y)                # latitude  phi    in (-pi/2, pi/2)
    cos_phi = torch.cos(phi)
    u = torch.stack([cos_phi * torch.cos(lam), cos_phi * torch.sin(lam), torch.sin(phi)], dim=-1)
    return u.reshape(-1, 3), cos_phi.reshape(-1)  # rays [N, 3], solid-angle weights w_i [N]


def sample_ray_aligned_targets(z_teacher: torch.Tensor, u_student: torch.Tensor, r_s: torch.Tensor, r_t: torch.Tensor | None = None):
    """Eq. (1)-(3): transport student rays u_i to teacher frame and seam-wrapped bilinear sample Z_T."""
    b, d, h_t, w_t = z_teacher.shape
    r_rel = r_s if r_t is None else torch.bmm(r_t.transpose(1, 2), r_s)   # R_T^{-1} R_S [B, 3, 3]
    u_t = torch.einsum("bij,nj->bni", r_rel, u_student)                   # u_i^T in S^2  [B, N, 3]

    lam_t = torch.atan2(u_t[..., 1], u_t[..., 0])                         # [-pi, pi]
    phi_t = torch.asin(u_t[..., 2].clamp(-1.0 + 1e-6, 1.0 - 1e-6))        # [-pi/2, pi/2]
    x_norm = torch.remainder(lam_t / (2.0 * math.pi) + 0.5, 1.0)          # [0, 1) periodic longitude
    y_norm = 0.5 - phi_t / math.pi                                        # [0, 1] latitude

    # Circular pad 1 column on both sides of Z_T to wrap the +/-pi longitudinal seam smoothly
    z_pad = torch.cat([z_teacher[..., -1:], z_teacher, z_teacher[..., :1]], dim=-1)  # [B, D, H_T, W_T+2]
    gx = 2.0 * ((x_norm * w_t + 1.0) / (w_t + 2.0)) - 1.0                 # normalized [-1, 1] in W_T+2
    gy = 2.0 * y_norm - 1.0                                               # normalized [-1, 1] in H_T
    sample_grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)              # [B, N, 1, 2]

    sampled = F.grid_sample(z_pad, sample_grid, mode="bilinear", padding_mode="border", align_corners=False)
    t_aligned = sampled.squeeze(-1).transpose(1, 2)                       # [B, N, D]
    return F.layer_norm(t_aligned, (d,))                                  # Eq. (3): LN(bilinear(Z_T, pi(...)))


class PlainViTEncoder(nn.Module):
    """Unmodified standard ViT backbone (e.g., DINOv3-L / V-JEPA 2.1-L layout, patch_size=16)."""
    def __init__(self, dim: int = 1024, depth: int = 24, heads: int = 16, max_patches: int = 1152, patch_size: int = 16):
        super().__init__()
        self.patch_size = patch_size
        self.dim = dim
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, max_patches, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=dim * 4,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)

    def _interp_pos(self, n_tokens: int) -> torch.Tensor:
        if n_tokens == self.pos_embed.shape[1]:
            return self.pos_embed
        pos = self.pos_embed.transpose(1, 2)
        return F.interpolate(pos, size=n_tokens, mode="linear", align_corners=False).transpose(1, 2)

    def forward(self, erp_img: torch.Tensor, visible_idx: torch.Tensor | None = None) -> torch.Tensor:
        tokens = self.patch_embed(erp_img).flatten(2).transpose(1, 2)     # [B, H_p*W_p, D]
        tokens = tokens + self._interp_pos(tokens.shape[1])
        if visible_idx is not None:
            idx = visible_idx.unsqueeze(-1).expand(-1, -1, self.dim)
            tokens = torch.gather(tokens, dim=1, index=idx)               # [B, |C|, D]
        return self.norm(self.blocks(tokens))


class LightweightJEPAPredictor(nn.Module):
    """Sec. 4.1 & 5.1: width-384, 12-head transformer predicting dense latent targets over C U M."""
    def __init__(self, enc_dim: int = 1024, pred_dim: int = 384, depth: int = 12, heads: int = 12, n_student_patches: int = 512):
        super().__init__()
        self.pred_dim = pred_dim
        self.n_patches = n_student_patches
        self.in_proj = nn.Linear(enc_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, pred_dim) * 0.02)
        self.pred_pos = nn.Parameter(torch.randn(1, n_student_patches, pred_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=pred_dim, nhead=heads, dim_feedforward=pred_dim * 4,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(pred_dim)
        self.out_proj = nn.Linear(pred_dim, enc_dim)

    def forward(self, z_context: torch.Tensor, visible_idx: torch.Tensor) -> torch.Tensor:
        b = z_context.shape[0]
        ctx_small = self.in_proj(z_context)                               # [B, |C|, 384]
        canvas = self.mask_token.expand(b, self.n_patches, self.pred_dim).clone()
        scatter_idx = visible_idx.unsqueeze(-1).expand(-1, -1, self.pred_dim)
        canvas.scatter_(dim=1, index=scatter_idx, src=ctx_small.to(canvas.dtype))
        h = self.norm(self.blocks(canvas + self.pred_pos))                # [B, 512, 384]
        return self.out_proj(h)                                           # p [B, 512, D]


class Minimal360JEPA(nn.Module):
    """Complete 360°-JEPA-C training wrapper + zero-overhead bare-encoder inference."""
    def __init__(self, dim: int = 1024, enc_depth: int = 24, enc_heads: int = 16, pred_depth: int = 12, lam_vis: float = 0.5):
        super().__init__()
        self.lam_vis = lam_vis
        self.student = PlainViTEncoder(dim=dim, depth=enc_depth, heads=enc_heads)
        self.teacher = copy.deepcopy(self.student).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.predictor = LightweightJEPAPredictor(enc_dim=dim, pred_dim=384, depth=pred_depth, heads=12, n_student_patches=512)
        rays, weights = erp_patch_rays(16, 32)
        self.register_buffer("student_rays", rays)                        # [512, 3]
        self.register_buffer("solid_weights", weights)                    # [512] w_i = cos(phi_i)

    @torch.no_grad()
    def update_teacher_ema(self, momentum: float = 0.996):
        for ps, pt in zip(self.student.parameters(), self.teacher.parameters()):
            pt.data.mul_(momentum).add_(ps.data, alpha=1.0 - momentum)

    def forward(self, erp_student_rot: torch.Tensor, erp_teacher_upright: torch.Tensor,
                r_s: torch.Tensor, visible_idx: torch.Tensor, masked_idx: torch.Tensor):
        # 1. Student encodes ONLY visible tokens C (256 of 512 patches at 256x512)
        z_ctx = self.student(erp_student_rot, visible_idx=visible_idx)    # [B, 256, D]
        pred = self.predictor(z_ctx, visible_idx=visible_idx)             # [B, 512, D]

        # 2. Momentum teacher encodes full denser upright panorama (384x768 -> 24x48 = 1152 tokens)
        with torch.no_grad():
            h_t = erp_teacher_upright.shape[-2] // 16                     # 24
            w_t = erp_teacher_upright.shape[-1] // 16                     # 48
            z_t_tokens = F.layer_norm(self.teacher(erp_teacher_upright), (pred.shape[-1],))
            z_t_grid = z_t_tokens.transpose(1, 2).reshape(-1, pred.shape[-1], h_t, w_t)  # [B, D, 24, 48]
            targets = sample_ray_aligned_targets(z_t_grid, self.student_rays, r_s)       # [B, 512, D]

        # 3. Eq. (5)-(6): Solid-angle quadrature L1 loss over masked M and visible C rays
        ell = (pred - targets.detach()).abs().mean(dim=-1)                # [B, 512]
        w_m = self.solid_weights[masked_idx]                              # [B, 256]
        w_c = self.solid_weights[visible_idx]                             # [B, 256]
        ell_m = torch.gather(ell, 1, masked_idx)                          # [B, 256]
        ell_c = torch.gather(ell, 1, visible_idx)                         # [B, 256]

        d_masked = (w_m * ell_m).sum(dim=-1) / w_m.sum(dim=-1)
        d_visible = (w_c * ell_c).sum(dim=-1) / w_c.sum(dim=-1)
        loss = (d_masked + self.lam_vis * d_visible).mean()
        return {"loss": loss, "loss_masked": d_masked.mean(), "loss_visible": d_visible.mean(),
                "pred": pred, "targets": targets, "z_t_grid": z_t_grid}

    @torch.no_grad()
    def forward_inference(self, erp_img: torch.Tensor) -> torch.Tensor:
        """Deployment: Teacher & Predictor discarded -> 0 added parameters or GFLOPs!"""
        return self.student(erp_img, visible_idx=None)                    # [B, 512, D]
