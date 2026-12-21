"""
Evidence-Labeled Single-GPU Real Run Data & Spherical Ray-Alignment Benchmark for 360°-JEPA (arXiv:2612.22573)
Produces JSON benchmark report for visual explainer animation & open-source verification.
"""
from __future__ import annotations
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import time
import torch
import torch.nn as nn

from minimal_360_jepa import Minimal360JEPA, erp_patch_rays, sample_ray_aligned_targets


def rotation_matrix_x(deg: float, device: torch.device) -> torch.Tensor:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], device=device, dtype=torch.float32)


def rotation_matrix_z(deg: float, device: torch.device) -> torch.Tensor:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=torch.float32)


def make_quadrant_block_mask(batch_size: int, h_p: int = 16, w_p: int = 32, device: torch.device = torch.device("cpu")):
    """Sec. 5.1: 4-block masking leaving exactly half (256 of 512) student patches visible."""
    vis_list, mask_list = [], []
    for b in range(batch_size):
        grid = torch.zeros((h_p, w_p), dtype=torch.bool, device=device)
        # Mask two 8x16 quadrants (checkerboard quadrants -> 2 * 128 = 256 masked, 256 visible)
        if b % 2 == 0:
            grid[0:8, 0:16] = True
            grid[8:16, 16:32] = True
        else:
            grid[0:8, 16:32] = True
            grid[8:16, 0:16] = True
        flat = grid.reshape(-1)
        masked_idx = torch.nonzero(flat, as_tuple=False).squeeze(-1)
        visible_idx = torch.nonzero(~flat, as_tuple=False).squeeze(-1)
        vis_list.append(visible_idx)
        mask_list.append(masked_idx)
    return torch.stack(vis_list, dim=0), torch.stack(mask_list, dim=0)


def render_spherical_harmonic_panorama(h: int, w: int, r_cam: torch.Tensor) -> torch.Tensor:
    """Render an analytical 3-channel spherical field I(R_cam @ u) on an HxW ERP grid."""
    rays, _ = erp_patch_rays(h, w, device=r_cam.device)  # [H*W, 3]
    world_rays = torch.einsum("bij,nj->bni", r_cam, rays)
    x, y, z = world_rays[..., 0], world_rays[..., 1], world_rays[..., 2]
    ch0 = 0.5 * x + 0.5 * z
    ch1 = x * y + 0.3 * (3.0 * z * z - 1.0)
    ch2 = y * z - 0.4 * x
    img = torch.stack([ch0, ch1, ch2], dim=1).reshape(r_cam.shape[0], 3, h, w)
    return img


def shape_info(t: torch.Tensor) -> dict:
    return {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""), "device": str(t.device)}


def run_single_gpu_benchmark(out_path: Path):
    torch.manual_seed(42)
    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if has_cuda else "cpu")
    evidence_label = "ACTUAL-CUDA" if has_cuda else "ACTUAL-CPU"

    # Paper ViT-L configuration (Sec. 5.1): dim=1024, enc_depth=24, enc_heads=16, pred_dim=384, pred_depth=12
    # If CPU smoke, use reduced depth=4 while keeping exact paper tensor widths/grids; on GPU run full 24L + 12L!
    enc_depth = 24 if has_cuda else 4
    pred_depth = 12 if has_cuda else 4
    use_amp = has_cuda

    if has_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    model = Minimal360JEPA(dim=1024, enc_depth=enc_depth, enc_heads=16, pred_depth=pred_depth, lam_vis=0.5).to(device)

    # Record module forward hooks
    hook_records = []
    watched = {
        "student.patch_embed": model.student.patch_embed,
        "student.blocks": model.student.blocks,
        "student.norm": model.student.norm,
        "predictor.in_proj": model.predictor.in_proj,
        "predictor.blocks": model.predictor.blocks,
        "predictor.out_proj": model.predictor.out_proj,
        "teacher.patch_embed": model.teacher.patch_embed,
        "teacher.blocks": model.teacher.blocks,
    }
    handles = []
    for name, mod in watched.items():
        def _make_hook(mname):
            def _hook(_m, inp, out):
                in_s = shape_info(inp[0]) if inp and isinstance(inp[0], torch.Tensor) else None
                out_s = shape_info(out) if isinstance(out, torch.Tensor) else None
                hook_records.append({"module": mname, "input": in_s, "output": out_s})
            return _hook
        handles.append(mod.register_forward_hook(_make_hook(name)))

    batch_size = 2
    # Sample 1: 60-deg pitch tilt + 35-deg yaw (crosses +/-pi seam & stretches poles!)
    # Sample 2: 85-deg extreme tilt (near-90-deg camera tilt from Fig. 4)
    r1 = rotation_matrix_z(35.0, device) @ rotation_matrix_x(60.0, device)
    r2 = rotation_matrix_z(-110.0, device) @ rotation_matrix_x(85.0, device)
    r_s = torch.stack([r1, r2], dim=0)  # [2, 3, 3] in SO(3)
    r_t = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, 3, 3)

    erp_student_rot = render_spherical_harmonic_panorama(256, 512, r_s)      # [2, 3, 256, 512]
    erp_teacher_upright = render_spherical_harmonic_panorama(384, 768, r_t)  # [2, 3, 384, 768]
    visible_idx, masked_idx = make_quadrant_block_mask(batch_size, 16, 32, device=device)

    # Verify exact analytical ray transport alignment on true spherical field before ViT encoding
    teacher_patch_field, _ = erp_patch_rays(24, 48, device=device)
    z_analytic_t = teacher_patch_field.T.unsqueeze(0).expand(batch_size, 3, 1152).reshape(batch_size, 3, 24, 48)
    # Without LayerNorm, bilinear ray transport of unit world rays u should match R_S @ u_student!
    u_true_world = torch.einsum("bij,nj->bni", r_s, model.student_rays)  # [2, 512, 3]
    # Direct bilinear sample check across +/-pi seam
    lam_t = torch.atan2(u_true_world[..., 1], u_true_world[..., 0])
    phi_t = torch.asin(u_true_world[..., 2].clamp(-1 + 1e-6, 1 - 1e-6))
    xn = torch.remainder(lam_t / (2 * math.pi) + 0.5, 1.0)
    yn = 0.5 - phi_t / math.pi
    z_pad = torch.cat([z_analytic_t[..., -1:], z_analytic_t, z_analytic_t[..., :1]], dim=-1)
    gx = 2.0 * ((xn * 48.0 + 1.0) / 50.0) - 1.0
    gy = 2.0 * yn - 1.0
    sampled_u = torch.nn.functional.grid_sample(
        z_pad, torch.stack([gx, gy], dim=-1).unsqueeze(2), mode="bilinear", padding_mode="border", align_corners=False
    ).squeeze(-1).transpose(1, 2)
    sampled_u = torch.nn.functional.normalize(sampled_u, dim=-1)
    aligned_ray_cosine = (sampled_u * u_true_world).sum(dim=-1).mean().item()
    naive_unaligned_cosine = (model.student_rays.unsqueeze(0) * u_true_world).sum(dim=-1).mean().item()

    # Execute forward + backward + EMA step
    if has_cuda:
        torch.cuda.synchronize(device)
    t_fwd0 = time.perf_counter()
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        out = model(erp_student_rot, erp_teacher_upright, r_s, visible_idx, masked_idx)
        loss = out["loss"]
    loss.backward()
    model.update_teacher_ema(momentum=0.996)
    if has_cuda:
        torch.cuda.synchronize(device)
    fwd_bwd_ms = (time.perf_counter() - t_fwd0) * 1000.0

    for h in handles:
        h.remove()

    # Execute bare-encoder zero-overhead inference check
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        inf_tokens = model.forward_inference(erp_student_rot)

    student_params = sum(p.numel() for p in model.student.parameters())
    predictor_params = sum(p.numel() for p in model.predictor.parameters())
    teacher_params = sum(p.numel() for p in model.teacher.parameters())

    w_rows = model.solid_weights.reshape(16, 32)[:, 0].detach().cpu().tolist()
    src_bytes = Path(__file__).with_name("minimal_360_jepa.py").read_bytes()

    report = {
        "schema_version": "1.0",
        "project": "360-JEPA-minimal-repro",
        "paper": "360°-JEPA: Latent Prediction Is All You Need (arXiv:2612.22573v2)",
        "official_code_released": False,
        "implementation_note": "Paper-exact minimal PyTorch reference implementation of Equations (1)-(6) & Section 5.1",
        "evidence_label": evidence_label,
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_sha256": hashlib.sha256(src_bytes).hexdigest(),
        "environment": {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0) if has_cuda else "CPU",
            "gpu_capability": ".".join(map(str, torch.cuda.get_device_capability(0))) if has_cuda else None,
            "amp_dtype": "bfloat16" if use_amp else "float32",
            "enc_depth_executed": enc_depth,
            "pred_depth_executed": pred_depth,
        },
        "parameters": {
            "student_encoder_params": student_params,
            "predictor_params": predictor_params,
            "momentum_teacher_params_frozen": teacher_params,
            "training_trainable_params": student_params + predictor_params,
            "inference_deployed_params": student_params,
            "inference_added_overhead_params": 0,
        },
        "measured_performance": {
            "batch_size": batch_size,
            "forward_backward_ema_ms": round(fwd_bwd_ms, 2),
            "total_script_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if has_cuda else None,
            "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2) if has_cuda else None,
        },
        "spherical_geometry_verification": {
            "rotations_tested_deg": [
                {"sample": 0, "tilt_x_deg": 60.0, "yaw_z_deg": 35.0},
                {"sample": 1, "tilt_x_deg": 85.0, "yaw_z_deg": -110.0},
            ],
            "so3_orthogonality_max_err": float((torch.bmm(r_s.transpose(1, 2), r_s) - r_t).abs().max().item()),
            "naive_planar_grid_ray_cosine_under_tilt": round(naive_unaligned_cosine, 5),
            "ray_transported_seam_wrapped_cosine": round(aligned_ray_cosine, 5),
            "solid_angle_weights_by_latitude_row_0_to_15": [round(v, 4) for v in w_rows],
            "equator_vs_pole_weight_ratio": round(max(w_rows) / min(w_rows), 2),
        },
        "single_gpu_data_flow": {
            "erp_student_rot": shape_info(erp_student_rot),
            "erp_teacher_upright": shape_info(erp_teacher_upright),
            "visible_idx_C": shape_info(visible_idx),
            "masked_idx_M": shape_info(masked_idx),
            "teacher_spatial_grid_Z_T": shape_info(out["z_t_grid"]),
            "ray_aligned_targets_t": shape_info(out["targets"]),
            "predictor_dense_output_p": shape_info(out["pred"]),
            "inference_bare_student_output": shape_info(inf_tokens),
            "loss_values": {
                "total_loss": round(float(out["loss"].item()), 5),
                "D_masked": round(float(out["loss_masked"].item()), 5),
                "D_visible": round(float(out["loss_visible"].item()), 5),
                "lambda_visible": 0.5,
            },
        },
        "module_layer_shapes": hook_records,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_single_gpu_benchmark(Path(__file__).with_name("single_gpu_run_data.json"))
