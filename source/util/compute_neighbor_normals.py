import torch
import torch.nn.functional as F

def compute_neighbor_normals(rel_xyz: torch.Tensor,
                             normalize: bool = True,
                             mode: str = "avgpair",
                             center_normal: torch.Tensor = None,
                             eps: float = 1e-6) -> torch.Tensor:
\
\
\
\
\
\
\
       
    assert rel_xyz.dim() == 4
    if rel_xyz.size(-1) == 3:                                            
        v = rel_xyz
    elif rel_xyz.size(1) == 3:                       
        v = rel_xyz.permute(0, 2, 3, 1).contiguous()
    else:
        raise ValueError("rel_xyz must be (B,3,N,K) or (B,N,K,3)")

    B, N, K, _ = v.shape
    if K < 2:
        raise ValueError("K must be >= 2 for cross products")

    if mode == "avgpair":
        v_prev = torch.roll(v, 1,  dims=2)        
        v_next = torch.roll(v, -1, dims=2)        
        n = torch.cross(v_prev, v,  dim=-1) + torch.cross(v, v_next, dim=-1)
    elif mode == "mean":
        r = v.norm(dim=-1, keepdim=True)                            
        w = (r + eps).reciprocal()                               
        v_sum = (w * v).sum(dim=2, keepdim=True)                    
        w_sum = w.sum(dim=2, keepdim=True)                          
        v_mean_excl = (v_sum - w * v) / (w_sum - w + eps)         
        n = torch.cross(v, v_mean_excl, dim=-1)
    else:
        raise ValueError("mode must be 'avgpair' or 'mean'")

                           
    if mode == "avgpair":
        mag = n.norm(dim=-1, keepdim=True)                          
        weak = (mag < 1e-4).float()
                   
        r = v.norm(dim=-1, keepdim=True)
        w = (r + eps).reciprocal()
        v_mean = (w * v).sum(dim=2, keepdim=True) / (w.sum(dim=2, keepdim=True) + eps)
        n_fallback = torch.cross(v, v_mean, dim=-1)
        n = n * (1.0 - weak) + n_fallback * weak

    if normalize:
        n = F.normalize(n, p=2, dim=-1, eps=eps)

                      
    if center_normal is not None:
                                             
        cn = center_normal.permute(0,2,1).unsqueeze(1)              
                                      
        sign = torch.sign((n * cn).sum(dim=-1, keepdim=True) + eps)
        n = n * sign

    return n.permute(0, 3, 1, 2).contiguous()                       
