                       
\
\
\
\
\
\
\
\
\
\
\
\
\
   

from typing import Optional, Tuple

import torch


def parse_pointcloud_inputs(
    pointcloud,
    normals: Optional[torch.Tensor] = None,
    extra: Optional[torch.Tensor] = None,
    require_normals: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
\
\
\
\
\
       
    extras = extra
    pc = pointcloud

    if isinstance(pc, dict):
        if normals is None:
            normals = pc.get('normals', None)
        if extras is None:
            extras = pc.get('extra_feat', None)
        pc = pc.get('xyz')

    if normals is not None:
                                
        xyz = pc
        if not isinstance(xyz, torch.Tensor):
            xyz = torch.as_tensor(xyz)
        if xyz.dim() != 3:
            raise ValueError("xyz 期望为 3 维张量 (B,N,3) 或 (B,3,N)")
        if xyz.size(1) <= 16 and xyz.size(2) > xyz.size(1):
            xyz = xyz.transpose(1, 2).contiguous()
        else:
            xyz = xyz.contiguous()

        normals_t = normals
        if not isinstance(normals_t, torch.Tensor):
            normals_t = torch.as_tensor(normals_t, dtype=xyz.dtype, device=xyz.device)
        else:
            normals_t = normals_t.to(device=xyz.device, dtype=xyz.dtype)
        if normals_t.dim() != 3:
            raise ValueError("normals 期望为 3 维张量 (B,N,3) 或 (B,3,N)")
        if normals_t.size(-1) == 3:
            normals_t = normals_t.transpose(1, 2).contiguous()
        elif normals_t.size(1) == 3:
            normals_t = normals_t.contiguous()
        else:
            raise ValueError("normals 形状非法，应为 (B,N,3) 或 (B,3,N)")

        extras_t = extras
        if isinstance(extras_t, torch.Tensor):
            if extras_t.dim() == 3 and extras_t.size(-1) == xyz.size(1):
                extras_t = extras_t.transpose(1, 2).contiguous()
            elif extras_t.dim() == 3 and extras_t.size(1) == xyz.size(1):
                extras_t = extras_t.permute(0, 2, 1).contiguous()
            else:
                extras_t = extras_t.contiguous()
        else:
            extras_t = None
        normals_out = normals_t
        extras_out = extras_t
        xyz_out = xyz
    else:
                                
        if not isinstance(pc, torch.Tensor):
            pc = torch.as_tensor(pc)
        if pc.dim() != 3:
            raise ValueError("pointcloud 期望为 3 维张量 (B,N,C) 或 (B,C,N)")
        if pc.size(1) <= 16 and pc.size(2) > pc.size(1):
            pc = pc.transpose(1, 2).contiguous()
        else:
            pc = pc.contiguous()

        xyz_out = pc[..., :3].contiguous()
        feat = pc[..., 3:]
        if feat.numel() == 0:
            normals_out = None
            extras_out = None
        else:
            feat_nc = feat.transpose(1, 2).contiguous()
            normals_out = feat_nc[:, :3, :].contiguous() if feat_nc.size(1) >= 3 else None
            extras_out = feat_nc[:, 3:, :].contiguous() if feat_nc.size(1) > 3 else None

    if normals_out is None and require_normals:
        raise AssertionError("需要 normal_channel=True，确保输入包含法向 (B,3,N)")

    return xyz_out, normals_out, extras_out
