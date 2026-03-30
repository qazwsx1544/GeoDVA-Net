                                     
from typing import Tuple, Optional
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from lib.pointops.functions import pointops
from util.compute_neighbor_normals import compute_neighbor_normals
from util.pt_util import RandLAAttnPool_Shared, RandLALocSE_Shared

                                  
_GCVA_IGNORE_WARN_SHOWN = False

                                                   
class BatchNorm1d(nn.BatchNorm1d): pass
class BatchNorm2d(nn.BatchNorm2d): pass

class Conv1d(nn.Sequential):
    def __init__(self, c_in, c_out, bn=True, act=True, bias=False):
        layers = [nn.Conv1d(c_in, c_out, 1, bias=bias)]
        if bn:  layers.append(BatchNorm1d(c_out))
        if act: layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)

class Conv2d(nn.Sequential):
    def __init__(self, c_in, c_out, bn=True, act=True, bias=False):
        layers = [nn.Conv2d(c_in, c_out, 1, bias=bias)]
        if bn:  layers.append(BatchNorm2d(c_out))
        if act: layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)

                                                          
class ResE(nn.Module):
\
\
\
\
       
    def __init__(self, ch: int):
        super().__init__()
        self.branch1 = Conv1d(ch, ch, bn=True, act=True)
        self.branch2 = nn.Sequential(
            Conv1d(ch, ch, bn=True, act=True),
            Conv1d(ch, ch, bn=True, act=False),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
                                        
        restore_shape = None
        if x.dim() == 4:
            B, C, N, K = x.shape
            x = x.view(B, C, N * K)
            restore_shape = (B, C, N, K)
        y = self.branch1(x) + self.branch2(x)
        y = self.relu(y)
        if restore_shape is not None:
            y = y.view(*restore_shape)
        return y

                                                           
class ACNNOrderNeighbors(nn.Module):
    def __init__(self, ccw: bool = True, start: str = 'farthest', eps: float = 1e-6, use_input_normals: bool = True):
        super().__init__()
        assert start in ('farthest', 'nearest', 'first')
        self.ccw, self.start, self.eps = ccw, start, eps
        self.use_input_normals = use_input_normals
        self._align_cos_tol = 0.5
        self._warned_replace = False
        self._unit_len_tol = 1e-3
        self._degenerate_ratio = 1.2
        self._orth_tol = 1e-2
        self._warned_degenerate = False

    @staticmethod
    def _pca_normals(rel: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
\
\
\
           
        B, _, N, K = rel.shape
        device = rel.device
        R = rel.permute(0, 2, 3, 1).contiguous().view(B * N, K, 3)
        if device.type == 'cuda':
            R_clone = R.detach().contiguous().clone()
            R_cpu = R_clone.to('cpu')
        else:
            R_cpu = R.detach().contiguous().clone()
        Rc = R_cpu - R_cpu.mean(dim=1, keepdim=True)                      
        cov = torch.matmul(Rc.transpose(1, 2), Rc).div(max(1, K))
        _, evecs = torch.linalg.eigh(cov)                                 
        n = evecs[:, :, 0]
        n = n.view(B, N, 3).permute(0, 2, 1).contiguous()
        n = n.to(device)
        return F.normalize(n, dim=1, eps=eps)

    @staticmethod
    def _pca_tangent(p: torch.Tensor, normals: torch.Tensor, ref_vec: torch.Tensor, eps: float = 1e-6):
        B, _, N, K = p.shape
        device = p.device
        P = p.permute(0, 2, 3, 1).contiguous().view(B * N, K, 3)
        if device.type == 'cuda':
            P_cpu = P.detach().clone().to('cpu')
        else:
            P_cpu = P.detach().clone()
        P_centered = P_cpu - P_cpu.mean(dim=1, keepdim=True)
        cov = torch.matmul(P_centered.transpose(1, 2), P_centered).div(max(1, K))
        eigvals, evecs = torch.linalg.eigh(cov)
        anchor_cpu = evecs[:, :, -1]
        anchor = anchor_cpu.view(B, N, 3).permute(0, 2, 1).contiguous().to(device)
        anchor = anchor - (anchor * normals).sum(1, keepdim=True) * normals
        anchor = F.normalize(anchor, dim=1, eps=eps)
        ref_unit = F.normalize(ref_vec, dim=1, eps=eps)
        sign = torch.sign((anchor * ref_unit).sum(1, keepdim=True))
        sign[sign == 0] = 1.0
        anchor = anchor * sign
        eigvals_bn3 = eigvals.view(B, N, 3).to(device)
        max_eig = eigvals_bn3[..., 2].unsqueeze(1)
        anchor_norm = anchor.norm(dim=1, keepdim=True)
        invalid_anchor = (~torch.isfinite(anchor_norm)) | (anchor_norm < eps)
        fallback_mask = (max_eig < eps) | invalid_anchor
        if fallback_mask.any():
            norms = p.norm(dim=1)
            j0 = norms.argmax(dim=-1)
            p_bn3k = p.permute(0, 2, 1, 3).contiguous()
            idx_exp = j0.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 3, 1)
            fallback_vec = torch.gather(p_bn3k, -1, idx_exp).squeeze(-1).permute(0, 2, 1).contiguous()
            fallback_vec = fallback_vec - (fallback_vec * normals).sum(1, keepdim=True) * normals
            fallback_vec = F.normalize(fallback_vec, dim=1, eps=eps)
            anchor = torch.where(fallback_mask, fallback_vec, anchor)
        return anchor, eigvals_bn3

    def forward(self, rel: torch.Tensor, feat: torch.Tensor = None, normals: torch.Tensor = None):
        B, _, N, K = rel.shape
        eps = self.eps
        normals_geom = self._pca_normals(rel.contiguous(), eps=eps)

        use_input = self.use_input_normals and normals is not None
        if use_input:
            normals = normals.contiguous()
            normals = F.normalize(normals, dim=1, eps=eps)
            norm_len = normals.norm(dim=1)
            invalid_len = (~torch.isfinite(norm_len)) | (norm_len < eps)
            if invalid_len.any():
                mask = invalid_len.unsqueeze(1).expand_as(normals)
                normals = torch.where(mask, normals_geom, normals)
        else:
            normals = normals_geom
        normals = F.normalize(normals, dim=1, eps=eps)

        n_exp = normals.unsqueeze(-1)
        dot_rn = (rel * n_exp).sum(1, keepdim=True)
        p = rel - dot_rn * n_exp          

        norms = p.norm(dim=1)
        idx_farthest = norms.argmax(dim=-1)
        p_bn3k = p.permute(0, 2, 1, 3).contiguous()
        idx_far_exp = idx_farthest.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 3, 1)
        ref_vec_far = torch.gather(p_bn3k, -1, idx_far_exp).squeeze(-1).permute(0, 2, 1).contiguous()

        if self.start == 'farthest':
            idx_anchor = idx_farthest
        elif self.start == 'nearest':
            tmp = norms.clone()
            tmp[tmp <= eps] = float('inf')
            idx_anchor = tmp.argmin(dim=-1)
        else:
            idx_anchor = None

        if idx_anchor is not None:
            idx_exp = idx_anchor.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 3, 1)
            ref_vec = torch.gather(p_bn3k, -1, idx_exp).squeeze(-1).permute(0, 2, 1).contiguous()
        else:
            ref_vec = p[..., 0]

        c, eigvals_bn3 = self._pca_tangent(p, normals, ref_vec, eps=eps)
        eig_max = eigvals_bn3[..., 2].clamp_min(eps)
        eig_second = eigvals_bn3[..., 1].clamp_min(eps)
        ratio = eig_max / eig_second.clamp_min(eps)
        degenerate = (~torch.isfinite(ratio)) | (eig_second < eps) | (eig_max < eps) | (ratio < self._degenerate_ratio)

        orth_err = torch.abs((c * normals).sum(1))
        valid_mask = ~degenerate
        if valid_mask.any():
            max_orth = orth_err.masked_select(valid_mask).max()
            if torch.isnan(max_orth) or max_orth > self._orth_tol:
                raise AssertionError(
                    f"ACNNOrderNeighbors: PCA 切向未与法向正交，最大残差 {float(max_orth)}"
                )

        if degenerate.any():
            if not self._warned_degenerate:
                logging.getLogger(__name__).warning(
                    "ACNNOrderNeighbors: 检测到协方差退化，已回退至最远邻方向排序。"
                )
                self._warned_degenerate = True
            fallback_vec = F.normalize(ref_vec_far, dim=1, eps=eps)
            deg_mask_exp = degenerate.unsqueeze(1).expand_as(c)
            c = torch.where(deg_mask_exp, fallback_vec, c)

        c_exp = c.unsqueeze(-1)

        dot_cp = (c_exp * p).sum(1)
        c_norm = c.norm(dim=1).clamp_min(eps).unsqueeze(-1)
        p_norm = p.norm(dim=1).clamp_min(eps)
        cos = (dot_cp / (c_norm * p_norm)).clamp(-1.0, 1.0)

        cross = torch.cross(c_exp.expand_as(p), p, dim=1)                         
                                               
        sin_num = (cross * n_exp).sum(1)                                         
        sin_den = (c_norm * p_norm).clamp_min(eps)                               
        sin_hat = (sin_num / sin_den).clamp(-1.0, 1.0)                           
        theta = torch.atan2(sin_hat, cos)                                     
        idx = torch.argsort(theta, dim=-1, descending=self.ccw)

        def _reorder(t: torch.Tensor) -> torch.Tensor:
            B, C, N, K = t.shape
            idx_exp = idx.unsqueeze(1).expand(-1, C, -1, -1)
            return torch.gather(t, -1, idx_exp)

        rel_sorted = _reorder(rel)
        feat_sorted = _reorder(feat) if feat is not None else None
        return idx, rel_sorted, feat_sorted, normals

                                                                               
class TrigPosEmbed(nn.Module):
    def __init__(self, embed_dim=36, alpha=1000.0):
        super().__init__()
        assert embed_dim % 6 == 0, "embed_dim must be divisible by 6"
        self.embed_dim = embed_dim
        self.alpha = alpha
        num_pos_feats = embed_dim // 6
        omega_idx = torch.arange(num_pos_feats, dtype=torch.float32)
        scale = 12.0 * (2.0 * omega_idx - embed_dim / 12.0) / embed_dim
        omega = torch.pow(alpha, scale)
        self.register_buffer('omega', omega)

    def forward(self, coords):
        if coords.dim() == 4 and coords.shape[1] == 3:
            coords = coords.permute(0, 2, 3, 1).contiguous()
        B, N, K, _ = coords.shape
        coords_flat = coords.view(-1, 3)

        outs = []
        for axis in range(3):
            x = coords_flat[:, axis:axis+1]
            angles = x / self.omega.unsqueeze(0)
            outs.append(torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1))
        enc = torch.cat(outs, dim=-1)
        enc = enc.view(B, N, K, self.embed_dim).permute(0, 3, 1, 2)
        return enc.contiguous()

                                                                 
class PointTransformerV2Layer(nn.Module):
    def __init__(self,
                 c_in: int,
                 nsample: int = 16,
                 groups: int = 8,
                 attn_drop: float = 0.0,
                 attn_mode: str = 'gva',
                 eps: float = 1e-6):
        super().__init__()
        assert c_in % groups == 0, f"C({c_in}) must be divisible by groups({groups})"
        self.c, self.g, self.cg = c_in, groups, c_in // groups
        self.nsample, self.attn_mode, self.eps = nsample, attn_mode, eps

        self.group = pointops.QueryAndGroup(nsample=nsample, use_xyz=True, exclude_self=True)

                                            
        self.q = nn.Conv1d(c_in, c_in, 1, bias=False)
        self.k = nn.Conv1d(c_in, c_in, 1, bias=False)
        self.v = nn.Conv1d(c_in, c_in, 1, bias=False)

                                          
        def pe_mlp():
            return nn.Sequential(
                nn.Conv1d(3, c_in, 1, bias=False), BatchNorm1d(c_in), nn.ReLU(inplace=True),
                nn.Conv1d(c_in, c_in, 1, bias=True)
            )
        self.delta_mul  = pe_mlp()
        self.delta_bias = pe_mlp()
        self.delta_feat = pe_mlp()
                                         
        nn.init.zeros_(self.delta_mul[-1].weight);  nn.init.ones_(self.delta_mul[-1].bias)
        nn.init.zeros_(self.delta_bias[-1].weight); nn.init.zeros_(self.delta_bias[-1].bias)
        nn.init.zeros_(self.delta_feat[-1].weight); nn.init.zeros_(self.delta_feat[-1].bias)

        self.feat_gate = nn.Parameter(torch.tensor(0.0))

        self.p_group = nn.Parameter(torch.ones(self.g, self.cg))
        self.bn_g = BatchNorm1d(self.g)
        self.act  = nn.ReLU(inplace=True)
        self.omega_mix = nn.Conv1d(self.g, self.g, 1, bias=True)

        if self.attn_mode == 'va':
            hidden = max(32, self.c // 2)
            self.omega_va = nn.Sequential(
                nn.Conv1d(self.c, hidden, 1, bias=True), nn.ReLU(inplace=True),
                nn.Conv1d(hidden, self.c, 1, bias=True)
            )
        if self.attn_mode == 'mlp':
            hidden = max(32, self.c // 2)
                                               
            self.mlp_nbr = nn.Sequential(
                nn.Conv1d(self.c, hidden, 1, bias=False), BatchNorm1d(hidden), nn.ReLU(inplace=True),
                nn.Conv1d(hidden, self.c, 1, bias=False), BatchNorm1d(self.c), nn.ReLU(inplace=True),
            )

        self.attn_drop = nn.Dropout(attn_drop) if attn_drop > 0 else nn.Identity()

        self.lbr = nn.Sequential(nn.Conv1d(c_in, c_in, 1, bias=False), BatchNorm1d(c_in), nn.ReLU(inplace=True))
        hidden = max(32, 2 * c_in)
        self.ffn = nn.Sequential(
            nn.Conv1d(c_in, hidden, 1, bias=False), BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Conv1d(hidden, c_in, 1, bias=False), BatchNorm1d(c_in),
        )

    def _group_linear(self, r: torch.Tensor) -> torch.Tensor:
                                                 
        B, C, NK = r.shape
        g, cg = self.g, self.cg
        r_g = r.view(B, g, cg, NK)
        p = self.p_group.view(1, g, cg, 1)
        w0 = (r_g * p).sum(dim=2)                            
        w  = self.omega_mix(self.act(self.bn_g(w0)))
        return w

    def forward(self, xyz: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        B, C, N = x.shape
        grouped, _ = self.group(xyz.contiguous(), xyz.contiguous(), x.contiguous())               
                               
        rel_4d = grouped[:, :3, :, :]                             
        nbr_4d = grouped[:, 3:, :, :]                             
        K = rel_4d.size(-1)

                             
        rel_flat = rel_4d.flatten(2)                             
        nbr_flat = nbr_4d.flatten(2)                             

                            
        q_n = self.q(x)                                         
        q_flat = q_n.unsqueeze(-1).expand(-1, -1, N, K).flatten(2)            
        k_flat = self.k(nbr_flat)                                
        v_flat = self.v(nbr_flat).contiguous()                   

                                    
        delta_mul  = self.delta_mul(rel_flat)                    
        delta_bias = self.delta_bias(rel_flat)                   
        delta_f    = self.delta_feat(rel_flat)                   

        r_flat = delta_mul * (q_flat - k_flat) + delta_bias            
        v_flat = v_flat + self.feat_gate * delta_f                     

        if self.attn_mode == 'mlp':
            v_m = self.mlp_nbr(v_flat)                                  
            v_m4 = v_m.view(B, C, N, K)
            f_max = v_m4.max(dim=-1).values                            
            f_avg = v_m4.mean(dim=-1)                                  
            return x + self.lbr(0.5 * (f_max + f_avg))

        if self.attn_mode == 'va':
                                          
            w_flat = self.omega_va(r_flat)                              
            a_flat = self.attn_drop(F.softmax(w_flat, dim=-1))            
            a_4d = a_flat.view(B, C, N, K)
            v_4d = v_flat.view(B, C, N, K)
            f_attn = (a_4d * v_4d).sum(dim=-1)                         
            y = x + self.lbr(f_attn)
            return y + self.ffn(y)

        w_g = self._group_linear(r_flat)                           
        a_g_flat = self.attn_drop(F.softmax(w_g, dim=-1))                     
        a_g = a_g_flat.view(B, self.g, N, K)                                    
        v_g = v_flat.view(B, self.g, self.cg, N, K)
        f_g = (a_g.unsqueeze(2) * v_g).sum(dim=-1).view(B, C, N)
        y = x + self.lbr(f_g)
        return y + self.ffn(y)

                                                           
class GeometricInfoExpand(nn.Module):
\
\
\
\
\
\
       
    def __init__(self, nsample: int = 40, mode: str = 'combo15',
                 align_normals: bool = True, eps: float = 1e-6):
        super().__init__()
        assert mode in ('pack12', 'pgcm14', 'combo15')
        self.nsample = nsample
        self.mode = mode
        self.align_normals = align_normals
        self.eps = eps
        self.group = pointops.QueryAndGroup(nsample=nsample, use_xyz=True)

    @staticmethod
    def _select_two_vectors_robust(nbr_rel: torch.Tensor, dist: torch.Tensor, eps: float = 1e-6):
\
\
\
           
        B, _, N, K = nbr_rel.shape
        mask_center = dist <= eps
        dist_masked = dist.masked_fill(mask_center, float('inf'))
                 
        idx1 = dist_masked.argmin(dim=-1, keepdim=True)           
        V1 = torch.gather(nbr_rel, -1, idx1.unsqueeze(1).expand(-1, 3, -1, -1)).squeeze(-1)           
        V1u = F.normalize(V1, dim=1, eps=eps).unsqueeze(-1)             
                      
        nbr_norm = nbr_rel.norm(dim=1, keepdim=True).clamp_min(eps)             
        cos = (nbr_rel * V1u).sum(1, keepdim=True) / nbr_norm                  
        score = (1.0 - cos.square()).squeeze(1)                              
        score = score.masked_fill(mask_center, float('-inf'))
        rep = torch.zeros_like(score, dtype=torch.bool)
        rep.scatter_(-1, idx1, True)
        score = score.masked_fill(rep, float('-inf'))
        idx2 = score.argmax(dim=-1, keepdim=True)                            
        V2 = torch.gather(nbr_rel, -1, idx2.unsqueeze(1).expand(-1, 3, -1, -1)).squeeze(-1)           
        return V1, V2

    @staticmethod
    def _curvature_eq9(n_center: torch.Tensor, n_neighbors: torch.Tensor,
                       dist: torch.Tensor, eps: float = 1e-6, align: bool = True) -> torch.Tensor:
\
\
\
\
           
        n_center = F.normalize(n_center, dim=1, eps=eps)
        n_neighbors = F.normalize(n_neighbors, dim=1, eps=eps)
        n_exp = n_center.unsqueeze(-1).expand_as(n_neighbors)
        if align:
            dot = (n_neighbors * n_exp).sum(1, keepdim=True)
            flip = (dot < 0).float()
            n_neighbors = n_neighbors - 2.0 * flip * n_neighbors
        cos_ij = (n_neighbors * n_exp).sum(1).clamp(-1.0, 1.0)            
        delta_n = torch.sqrt((2.0 - 2.0 * cos_ij).clamp_min(0.0))
        valid = dist > eps
        num = ((delta_n / dist.clamp_min(eps)) * valid).sum(-1)         
        den = valid.sum(-1).clamp(min=1)
        return (num / den).unsqueeze(1).contiguous()                      

    def forward(self, xyz: torch.Tensor,
                pi_abs: torch.Tensor = None,
                normals: torch.Tensor = None,
                return_normals: bool = False):
\
\
\
\
           
        B, N, _ = xyz.shape
        assert normals is not None and normals.shape[:2] == (B, 3),\
            "GIE 需要数据集法向 normals=(B,3,N)，请确保 normal_channel=True"

                            
        grouped, _ = self.group(xyz.contiguous(), xyz.contiguous(), features=normals.contiguous())               
        rel   = grouped[:, 0:3, :, :]             
        nbr_n = grouped[:, 3:6, :, :]             
        dist  = rel.norm(dim=1)                 

                     
        V1, V2 = self._select_two_vectors_robust(rel, dist, eps=self.eps)                    
        Pi = (pi_abs if pi_abs is not None else xyz).transpose(1, 2).contiguous()           
        len1 = V1.norm(dim=1, keepdim=True)
        len2 = V2.norm(dim=1, keepdim=True)
        centroid = (Pi + (Pi + V1) + (Pi + V2)) / 3.0

                      
        feat14 = torch.cat([Pi, V1, V2, len1, len2, centroid], dim=1)            

                
        n_center = F.normalize(normals, dim=1, eps=self.eps)                    
        kappa = self._curvature_eq9(n_center, nbr_n, dist,
                                    eps=self.eps, align=self.align_normals)           

        if self.mode == 'pgcm14':
            out = feat14                                                          
        elif self.mode == 'pack12':
                                    
            feat12 = torch.cat([Pi, V1, V2, kappa, len1, len2], dim=1)           
            out = feat12
        else:                                
            out = torch.cat([feat14, kappa], dim=1)                              

        return (out, n_center) if return_normals else out
                                                                
class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)
    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random = x.new_empty(shape).bernoulli_(keep)
        return x / keep * random

class GCVA(nn.Module):                                                  
    def __init__(self,
                 c_in: int,
                 nsample: int = 16,
                 dilations=(1, 2),
                 groups: int = 8,
                 attn_drop: float = 0.0,
                 use_rpn: bool = True,
                 drop_path: float = 0.0,
                 eps: float = 1e-6,
                 attn_mode: str = 'gva'):
        super().__init__()
        assert c_in % groups == 0, f"C({c_in}) must be divisible by groups({groups})"
        self.c = c_in
        self.g = groups
        self.cg = c_in // groups
        self.nsample = nsample
        self.dils = tuple(dilations)
        self.S = len(self.dils)
        self.use_rpn = use_rpn
        self.eps = eps

        self.group_ops = nn.ModuleList([
            pointops.QueryAndGroup(nsample=nsample * d, use_xyz=True, exclude_self=True)
            for d in self.dils
        ])

                                     
        self.q = nn.Conv1d(c_in, c_in, 1, bias=False)
        self.k = nn.Conv1d(c_in, c_in, 1, bias=False)
        self.v = nn.Conv1d(c_in, c_in, 1, bias=False)

        def pe_mlp():
            return nn.Sequential(
                nn.Conv1d(3, c_in, 1, bias=False), BatchNorm1d(c_in), nn.ReLU(inplace=True),
                nn.Conv1d(c_in, c_in, 1, bias=True)
            )
        self.delta_mul  = pe_mlp()
        self.delta_bias = pe_mlp()
        self.delta_feat = pe_mlp()
                        
        nn.init.zeros_(self.delta_mul[-1].weight);  nn.init.ones_(self.delta_mul[-1].bias)
        nn.init.zeros_(self.delta_bias[-1].weight); nn.init.zeros_(self.delta_bias[-1].bias)
        nn.init.zeros_(self.delta_feat[-1].weight); nn.init.zeros_(self.delta_feat[-1].bias)
        self.feat_gate  = nn.Parameter(torch.tensor(0.1))

        self.p_group = nn.Parameter(torch.ones(self.g, self.cg))
        self.bn_g = BatchNorm1d(self.g)
        self.act  = nn.ReLU(inplace=True)
        self.omega_mix = nn.Conv1d(self.g, self.g, 1, bias=True)

        self.logit_scale = nn.Parameter(torch.zeros(self.S))
        self.attn_drop = nn.Dropout(attn_drop) if attn_drop > 0 else nn.Identity()

        self.ms_mix = nn.Conv1d(c_in * self.S, c_in, 1, bias=False)
        self.lbr = nn.Sequential(nn.Conv1d(c_in, c_in, 1, bias=False),
                                 BatchNorm1d(c_in), nn.ReLU(inplace=True))
        self.ffn = nn.Sequential(
            nn.Conv1d(c_in, 2 * c_in, 1, bias=False), BatchNorm1d(2 * c_in), nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Conv1d(2 * c_in, c_in, 1, bias=False), BatchNorm1d(c_in)
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

                                            
        assert attn_mode in ('gva', 'va'), "attn_mode 必须为 'gva' 或 'va'"
        self.attn_mode = attn_mode
        if self.attn_mode == 'va':
            hidden = max(32, self.c // 2)
            self.omega_va = nn.Sequential(
                nn.Conv1d(self.c, hidden, 1, bias=True), nn.ReLU(inplace=True),
                nn.Conv1d(hidden, self.c, 1, bias=True)
            )
        else:
            self.omega_va = None

                                      
                                                                                     
        self.save_attn: bool = False
        self.last_attn = None

    def _group_linear(self, r_flat: torch.Tensor) -> torch.Tensor:
                                                   
        B, C, NK = r_flat.shape
        g, cg = self.g, self.cg
        r_g = r_flat.view(B, g, cg, NK)
        p   = self.p_group.view(1, g, cg, 1)
        w0  = (r_g * p).sum(dim=2)                              
        w   = self.omega_mix(self.act(self.bn_g(w0)))
        return w

    def forward(self, xyz: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        B, C, N = x.shape
        q_n = self.q(x)           

        f_ms = []
        if self.save_attn:
            self.last_attn = []
        for s, (dil, group) in enumerate(zip(self.dils, self.group_ops)):
            grouped, _ = group(xyz.contiguous(), xyz.contiguous(), x.contiguous())                
            rel_full = grouped[:, :3, :, :]
            nbr_full = grouped[:, 3:, :, :]
            rel = rel_full[..., ::dil].contiguous()                  
            nbr = nbr_full[..., ::dil].contiguous()                  
            K = rel.size(-1)

                                        
            if self.use_rpn:
                scale = rel.norm(dim=1, keepdim=True).mean(-1, keepdim=True).clamp_min(self.eps)
                rel_n = rel / scale
            else:
                rel_n = rel

                             
            rel_flat = rel_n.flatten(2)                             
            nbr_flat = nbr.flatten(2)                               
            q_flat = q_n.unsqueeze(-1).expand(-1, -1, N, K).flatten(2)            
            k_flat = self.k(nbr_flat)                               
            v_flat = self.v(nbr_flat)                               

            delta_mul  = self.delta_mul(rel_flat)                   
            delta_bias = self.delta_bias(rel_flat)                  
            delta_f    = self.delta_feat(rel_flat)                  

            r_flat = delta_mul * (q_flat - k_flat) + delta_bias
            v_flat = v_flat + self.feat_gate * delta_f

            tau = self.logit_scale[s].exp().view(1, 1, 1)
            if self.attn_mode == 'va':
                w_flat = self.omega_va(r_flat)                      
                a_flat = F.softmax(w_flat / tau, dim=-1)
                a_flat = self.attn_drop(a_flat)
                if self.save_attn:
                    a_g = a_flat.view(B, self.g, self.cg, N, K).mean(dim=2)             
                    self.last_attn.append(a_g.detach().cpu())
                f_attn = (a_flat.view(B, C, N, K) * v_flat.view(B, C, N, K)).sum(dim=-1)
                f_ms.append(f_attn)
            else:
                w_g = self._group_linear(r_flat)                    
                a_g = F.softmax(w_g / tau, dim=-1)
                a_g = self.attn_drop(a_g)
                if self.save_attn:
                    self.last_attn.append(a_g.view(B, self.g, N, K).detach().cpu())
                v_g = v_flat.view(B, self.g, self.cg, N, K)
                f_g = (a_g.view(B, self.g, N, K).unsqueeze(2) * v_g).max(dim=-1).values.contiguous().view(B, C, N)
                f_ms.append(f_g)

        f_cat = torch.cat(f_ms, dim=1)
        f_cat = self.ms_mix(f_cat)

        y = x + self.drop_path(self.lbr(f_cat))
        out = y + self.drop_path(self.ffn(y))
        return out


              
MultiScalePointTransformerV2Layer = GCVA

                                                                  
def voxel_fps_idx(xyz: torch.Tensor, target_n: int, init_cell: float = None) -> torch.Tensor:
    B, N, _ = xyz.shape
    device = xyz.device

    if init_cell is None:
        with torch.no_grad():
            samp = xyz[:, torch.randperm(N, device=device)[:min(512, N)], :]
            d2 = torch.cdist(xyz, samp).kthvalue(2, dim=-1).values
            d_med = d2.median(dim=1).values.clamp(min=1e-3)
        cell_b = 1.4 * d_med
    else:
        cell_b = torch.full((B,), float(init_cell), device=device)

    all_idx = []
    for b in range(B):
                                            
        min_b = xyz[b].min(dim=0).values
        k = torch.floor((xyz[b] - min_b) / cell_b[b]).to(torch.int64)
        base = k.min(dim=0).values
        kn = (k - base).to(torch.int64)
        Kx, Ky = kn[:, 0].max() + 1, kn[:, 1].max() + 1
        hid = (kn[:, 0] * Ky + kn[:, 1]) * (kn[:, 2].max() + 1) + kn[:, 2]
        uniq, inv = torch.unique(hid, return_inverse=True)
        M = int(uniq.numel())

                                                  
                                       
        first_mask = torch.zeros_like(inv, dtype=torch.bool)
                                        
                                                       
        order = torch.argsort(inv)
        inv_sorted = inv[order]
        is_first_sorted = torch.ones_like(inv_sorted, dtype=torch.bool)
        is_first_sorted[1:] = inv_sorted[1:] != inv_sorted[:-1]
        first_mask[order] = is_first_sorted
        rep = torch.nonzero(first_mask, as_tuple=False).squeeze(1)[:M]
        reps_xyz = xyz[b, rep, :].unsqueeze(0)

        if M >= target_n:
            sub = pointops.furthestsampling(reps_xyz, target_n)[0]
            choose = rep[sub]
        else:
            choose = rep.clone()
            need = target_n - M
            mask = torch.ones(N, dtype=torch.bool, device=device); mask[choose] = False
            rest_xyz = xyz[b, mask, :].unsqueeze(0)
            if rest_xyz.shape[1] >= need:
                add = pointops.furthestsampling(rest_xyz, need)[0]
                choose = torch.cat([choose, mask.nonzero(as_tuple=False).squeeze(1)[add]], dim=0)
            else:
                add = torch.randint(0, N, (need,), device=device)
                choose = torch.cat([choose, add], dim=0)
        all_idx.append(choose)
    return torch.stack(all_idx, dim=0)
class AnnularConv1xK(nn.Module):
\
\
\
\
\
       
    def __init__(self,
                 c_in: int,
                 c_out: int,
                 k: int = 3,
                 dilation: int = 1,
                 bn: bool = True,
                 act: bool = True,
                 bias: bool = False):
        super().__init__()
        assert k % 2 == 1, "建议奇数核以对称填充（中心对齐）"
        self.k = int(k)
        self.d = int(dilation)
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=k, dilation=self.d, bias=bias)
        self.bn = BatchNorm1d(c_out) if bn else nn.Identity()
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
                         
        B, C, N, K = x.shape
        pad_w = (self.k // 2) * self.d
        x_bn = x.permute(0, 2, 1, 3).contiguous().view(B * N, C, K)               
        x_pad = F.pad(x_bn, (pad_w, pad_w), mode='circular')
        y = self.conv(x_pad)
        y = self.bn(y)
        y = self.act(y)
                           
        y = y.view(B, N, -1, K).permute(0, 2, 1, 3).contiguous()
        return y
class NPFP(nn.Module):                          
    def __init__(self,
                 in_channels: int,
                 nsample: int = 40,
                 embed_dim: int = 36,
                 use_randla_agg: bool = False,
                 randla_dloc: int = None,
                 attn_hidden: int = 64,
                 pe_gate_init: float = 0.2,
                 sample_method: str = 'fps',                                    
                 dilation: int = 1,
                 exclude_self: bool = True,
                 use_annular: bool = True, 
                 annular_kernel: int = 3, 
                 annular_dilation: int = 1,
                 acnn_use_input_normals: bool = True):
        super().__init__()
        assert sample_method in ('fps', 'voxel_fps', 'rand')
        self.nsample, self.embed_dim = int(nsample), int(embed_dim)
        self.use_randla_agg = bool(use_randla_agg)
        self.sample_method = sample_method
        self.dilation = int(dilation)
        self.exclude_self = bool(exclude_self)

        self.group  = pointops.QueryAndGroup(nsample=nsample, use_xyz=True,
                                             dilation=self.dilation, exclude_self=self.exclude_self)
        self.tri_pe = TrigPosEmbed(embed_dim=embed_dim)
        self.use_tripe: bool = True                         
        self.res_e1 = ResE(in_channels)

        self.order_acnn  = ACNNOrderNeighbors(ccw=True, start='farthest', eps=1e-6,
                                              use_input_normals=bool(acnn_use_input_normals))
                                 
        self.use_annular = bool(use_annular)
        self.annular = AnnularConv1xK(
            embed_dim, embed_dim,
            k=annular_kernel,
            dilation=annular_dilation,
            bn=True, act=True, bias=False
        ) if self.use_annular else None
                                

                                            
        self.fc_align_1d = nn.Sequential(
            nn.Conv1d(2 * in_channels, embed_dim, 1, bias=False),
            BatchNorm1d(embed_dim), nn.ReLU(inplace=True),
        )
        self.res_e2 = ResE(embed_dim)

        self.out_cbr1d = nn.Sequential(nn.Conv1d(embed_dim, embed_dim, 1, bias=False),
                                       BatchNorm1d(embed_dim), nn.ReLU(inplace=True))
        self.out_cbr1d_cat = nn.Sequential(nn.Conv1d(embed_dim * 2, embed_dim, 1, bias=False),
                                           BatchNorm1d(embed_dim), nn.ReLU(inplace=True))

                                            
        self.pointnet_mlp_1d = nn.Sequential(
            Conv1d(embed_dim, embed_dim*2, bn=True, act=True, bias=False),
            Conv1d(embed_dim*2, embed_dim*2, bn=True, act=True, bias=False),
            Conv1d(embed_dim*2, embed_dim, bn=True, act=False, bias=False)
        )

        if self.use_randla_agg:
            d_loc = randla_dloc if randla_dloc is not None else max(16, embed_dim // 2)
            self.locse_sm    = RandLALocSE_Shared(d_loc=d_loc,   hidden=attn_hidden)
            self.attnpool_sm = RandLAAttnPool_Shared(c_nbr=embed_dim, d_loc=d_loc,
                                                      c_out=embed_dim, attn_hidden=attn_hidden)

        self.pe_gate = nn.Parameter(torch.tensor(pe_gate_init))

    def _sample_centers(self, xyz: torch.Tensor, M: int) -> torch.Tensor:
        B, N, _ = xyz.shape
        if self.sample_method == 'fps':
            return pointops.furthestsampling(xyz, M)
        elif self.sample_method == 'voxel_fps':
            return voxel_fps_idx(xyz, M)
        else:
            scores = torch.rand(B, N, device=xyz.device)
            return scores.topk(M, dim=1, largest=True).indices         

    def forward(self, xyz: torch.Tensor, feat: torch.Tensor,
                normals: torch.Tensor = None, return_idx: bool = False):
        B, N, _ = xyz.shape
        K = self.nsample
                                
                   
        idx = pointops.furthestsampling(xyz, N // 2)                                        
        idx = idx.to(torch.int).contiguous()                                             

        new_xyz = pointops.gathering(
            xyz.transpose(1, 2).contiguous(), idx
        ).transpose(1, 2).contiguous()

        normals_down = None
        if normals is not None:
            n_full = normals if normals.size(1) == 3 else normals.transpose(1, 2).contiguous()
            normals_down = pointops.gathering(n_full.contiguous(), idx).contiguous()

        grouped, _ = self.group(xyz.contiguous(), new_xyz.contiguous(), feat.contiguous())
        rel_coords_raw = grouped[:, :3, :, :].contiguous()
        neighbor_feat = self.res_e1(grouped[:, 3:, :, :])

        order_idx, rel_coords, neighbor_feat, _ = self.order_acnn(rel_coords_raw, neighbor_feat, normals=normals_down)

        center_feat = pointops.gathering(feat, idx).unsqueeze(-1).expand(-1, -1, -1, K)               
                                         
        cat_feat = torch.cat([center_feat, neighbor_feat], dim=1)                       
        cat_flat = cat_feat.flatten(2)                                                
        aligned_flat = self.fc_align_1d(cat_flat)                                    
        aligned_feat = aligned_flat.view(B, self.embed_dim, -1, K).contiguous()               

        if self.annular is not None:
            fused_feat_annular = self.annular(aligned_feat)
        else:
            fused_feat_annular = aligned_feat

                                           
        pe = self.tri_pe(rel_coords_raw.permute(0, 2, 3, 1).contiguous())
        pe = torch.gather(
            pe,
            -1,
            order_idx.unsqueeze(1).expand(-1, pe.size(1), -1, -1)
        )
                                                                            
        if self.use_tripe:
            fused_feat = (fused_feat_annular + pe) * pe
        else:
            fused_feat = fused_feat_annular

                                      
        pn_flat = self.pointnet_mlp_1d(fused_feat.flatten(2))                        
        pn_feat = pn_flat.view(B, self.embed_dim, -1, K).max(dim=-1).values

        if self.use_randla_agg:
            r_enc = self.locse_sm(new_xyz, rel_coords)
            agg   = self.attnpool_sm(fused_feat, r_enc)
            agg   = agg + pn_feat
            out   = self.out_cbr1d(agg)
        else:
            max_feat = fused_feat.max(dim=-1).values
            avg_feat = fused_feat.mean(dim=-1)
            pooled   = self.out_cbr1d_cat(torch.cat([max_feat, avg_feat], dim=1))
            pooled   = pooled + pn_feat
            out      = self.out_cbr1d(pooled)

        return (new_xyz, out, normals_down, idx) if return_idx else (new_xyz, out, normals_down)

            
IFELayer = NPFP

                                                                  
class GlobalPCT128_MS(nn.Module):
    def __init__(self, in_channels: int, nsample: int = 16,
                 dilations=(1,2), groups: int = 8, attn_drop: float = 0.0,
                 drop_path: float = 0.0):
        super().__init__()
        self.pre  = Conv1d(in_channels, 128, bn=True, act=True)
        self.mspt = GCVA(
            128, nsample=nsample, dilations=dilations,
            groups=groups, attn_drop=attn_drop,
            drop_path=drop_path, use_rpn=True
        )
        self.post = Conv1d(128, 128, bn=True, act=True)

    def forward(self, xyz: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        y = self.pre(x)
        y = self.mspt(xyz, y)
        y = self.post(y)
        return y

class PCTIFEModule_MS(nn.Module):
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
\
\
       
    def __init__(self, in_channels: int, ife_embed: int, nsample: int = 40,
                 pct_groups: int = 8, dilations=(1,2), attn_drop: float = 0.0,
                 drop_path: float = 0.0, use_randla_agg: bool = True,
                 ife_kwargs: Optional[dict] = None,
                 bridge_cfg: Optional[dict] = None,
                 global_embed: Optional[int] = 128,
                 use_global: bool = True):
        super().__init__()
        ife_kwargs = ife_kwargs or {}
        gcva_cfg = bridge_cfg.copy() if isinstance(bridge_cfg, dict) else {}
        primary_groups = int(pct_groups)

        self.global_embed = int(global_embed) if global_embed is not None else ife_embed
        self.enable_global: bool = bool(use_global)

        self.ife = NPFP(
            in_channels=in_channels,
            nsample=nsample,
            embed_dim=ife_embed,
            use_randla_agg=use_randla_agg,
            **ife_kwargs,
        )

                                           
        allowed_keys = {
            'nsample', 'dilations', 'ms_dilations', 'groups',
            'attn_drop', 'drop_path', 'use_rpn', 'eps', 'attn_mode'
        }
        if gcva_cfg:
            ignored = [k for k in list(gcva_cfg.keys()) if k not in allowed_keys]
            if ignored:
                global _GCVA_IGNORE_WARN_SHOWN
                if not _GCVA_IGNORE_WARN_SHOWN:
                    logging.getLogger(__name__).warning(
                        "PCTIFEModule_MS: 已忽略以下旧 SelfPositioningBridge 配置键：%s",
                        ', '.join(map(str, ignored))
                    )
                    _GCVA_IGNORE_WARN_SHOWN = True
                for key in ignored:
                    gcva_cfg.pop(key, None)

        if 'ms_dilations' in gcva_cfg and 'dilations' not in gcva_cfg:
            gcva_cfg['dilations'] = gcva_cfg.pop('ms_dilations')

        raw_dils = gcva_cfg.pop('dilations', dilations)
        if isinstance(raw_dils, str):
            raw_dils = [int(tok) for tok in raw_dils.replace(';', ',').split(',') if tok]
        elif isinstance(raw_dils, (list, tuple)):
            raw_dils = [int(x) for x in raw_dils]
        else:
            raw_dils = [int(raw_dils)]
        if not raw_dils:
            raw_dils = [1]
        gcva_cfg['dilations'] = tuple(raw_dils)

        gcva_cfg['nsample'] = int(gcva_cfg.get('nsample', nsample))
        gcva_cfg['groups'] = int(gcva_cfg.get('groups', primary_groups))
        gcva_cfg['attn_drop'] = float(gcva_cfg.get('attn_drop', attn_drop))
        gcva_cfg['drop_path'] = float(gcva_cfg.get('drop_path', drop_path))
        gcva_cfg.setdefault('use_rpn', True)
        gcva_cfg.setdefault('eps', 1e-6)
        gcva_cfg.setdefault('attn_mode', 'gva')
        gcva_cfg.pop('c_in', None)

        self.global_branch = GCVA(
            c_in=in_channels,
            **gcva_cfg,
        )

        self.global_proj = Conv1d(
            in_channels,
            self.global_embed,
            bn=True,
            act=True,
            bias=False,
        )
                          

    def forward(self, xyz: torch.Tensor, feat: torch.Tensor, normals: torch.Tensor = None):
        new_xyz, ife_out, normals_down, idx = self.ife(xyz, feat, normals=normals, return_idx=True)
        if ife_out.shape[1] != self.ife.embed_dim:
            raise ValueError(
                f"IFE 分支输出通道数 {ife_out.shape[1]} 与预设 {self.ife.embed_dim} 不一致，"
                f"请检查 PCTIFEModule_MS 的 embed_dim 配置。"
            )

        if self.enable_global:
            global_full = self.global_branch(xyz, feat)
            global_down = pointops.gathering(global_full.contiguous(), idx)
            global_feat = self.global_proj(global_down)
            if global_feat.shape[1] != self.global_embed:
                raise ValueError(
                    f"全局分支投影后通道数 {global_feat.shape[1]} 与预期 {self.global_embed} 不一致，"
                    "请检查 global_embed 或投影层设置。"
                )
        else:
                             
            B, _, M = ife_out.shape
            device, dtype = ife_out.device, ife_out.dtype
            global_feat = torch.zeros(B, self.global_embed, M, device=device, dtype=dtype)

        feat_cat = torch.cat([ife_out, global_feat], dim=1)
        return new_xyz, feat_cat, ife_out, normals_down, idx

             
class GatedSkip1d(nn.Module):
    def __init__(self, c: int, r: int = 8):
        super().__init__()
        mid = max(8, c // r)
        self.avg = nn.AdaptiveAvgPool1d(1)

        self.fc  = nn.Sequential(
            nn.Conv1d(c, mid, 1, bias=True), nn.ReLU(inplace=True),
            nn.Conv1d(mid, c, 1, bias=True), nn.Sigmoid()
        )
    def forward(self, x):
        w = self.fc(self.avg(x))
        return x * w
