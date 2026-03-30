                       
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
   

import torch
import torch.nn as nn
from typing import Optional
from model.pointweb.geodvanet_modules import (
    GeometricInfoExpand, PCTIFEModule_MS
)
from lib.pointops.functions import pointops
from model.pointweb.input_adapter import parse_pointcloud_inputs

__all__ = ['GeoDVANet']


class GeoDVANet(nn.Module):
    def __init__(self,
                 num_classes: int = 40,
                 nsample: int = 32,
                 use_input_feat: bool = True,                       
                 include_z_orig: bool = False,
                 extra_feat_dim: int = 3,                      
                 gie_mode: str = 'combo15',                  
                 ms_dilations=(1, 2),
                 pct_groups: int = 8,
                 attn_drop: float = 0.0,
                 drop_path: float = 0.0,
                 head_dropout_p: float = 0.5,
                 use_gie: bool = True):
        super().__init__()
        self.k = int(num_classes)
        self.use_input_feat = use_input_feat
        self.include_z_orig = include_z_orig
        self.extra_feat_dim = extra_feat_dim
        self.nsample = nsample
        self.use_gie = bool(use_gie)

                                   
        self.gie = GeometricInfoExpand(nsample=self.nsample, mode=gie_mode)
        if self.gie.mode == 'pgcm14':
            C0_geo = 14
        elif self.gie.mode == 'pack12':
            C0_geo = 12
        elif self.gie.mode == 'combo15':
            C0_geo = 15
        else:
            raise ValueError(f"Unknown GIE mode: {self.gie.mode}")

                                           
        C1_in = 72
        self.gie_proj_29to72 = nn.Sequential(
            nn.Conv1d(C0_geo + 3, C1_in, 1, bias=False),
            nn.BatchNorm1d(C1_in),
            nn.ReLU(inplace=True)
        )

                                                   
        C1_IFE, C2_IFE, C3_IFE, C4_IFE = 144, 288, 576, 576
        C_PCT = 128
        C1_CAT, C2_CAT, C3_CAT, C4_CAT = C1_IFE + C_PCT, C2_IFE + C_PCT, C3_IFE + C_PCT, C4_IFE + C_PCT

                                             
        self.stage1 = PCTIFEModule_MS(
            in_channels=C1_in, ife_embed=C1_IFE,
            nsample=16, pct_groups=pct_groups,
            dilations=ms_dilations, attn_drop=attn_drop,
            drop_path=drop_path, use_randla_agg=False
        )

        self.stage2 = PCTIFEModule_MS(
            in_channels=C1_CAT, ife_embed=C2_IFE,
            nsample=16, pct_groups=pct_groups,
            dilations=ms_dilations, attn_drop=attn_drop,
            drop_path=drop_path, use_randla_agg=False
        )

                                                    
        self.stage3 = PCTIFEModule_MS(
            in_channels=C2_CAT, ife_embed=C3_IFE,
            nsample=nsample, pct_groups=pct_groups,
            dilations=ms_dilations, attn_drop=attn_drop,
            drop_path=drop_path, use_randla_agg=False
        )

        self.stage4 = PCTIFEModule_MS(
            in_channels=C3_CAT, ife_embed=C4_IFE,
            nsample=nsample, pct_groups=pct_groups,
            dilations=ms_dilations, attn_drop=attn_drop,
            drop_path=drop_path, use_randla_agg=False
        )

                                    
        G_OUT = 288
                                                               
        G_IN = C1_CAT + C2_CAT + C3_CAT + C4_CAT
        self.global_mlp = nn.Sequential(
            nn.Conv1d(G_IN, G_OUT, 1, bias=False), nn.BatchNorm1d(G_OUT), nn.ReLU(inplace=True),
            nn.Conv1d(G_OUT, G_OUT, 1, bias=False), nn.BatchNorm1d(G_OUT), nn.ReLU(inplace=True),
        )

                                                             
        self.pre_logits_mlp = nn.Sequential(
            nn.Linear(2 * G_OUT, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=float(head_dropout_p)),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=float(head_dropout_p)),
        )
                      
        self.logits = nn.Linear(256, self.k)

                      
        self._dims = dict(C0_geo=C0_geo, C1_in=C1_in,
                          C1_CAT=C1_CAT, C2_CAT=C2_CAT, C3_CAT=C3_CAT, C4_CAT=C4_CAT,
                          C1_IFE=C1_IFE, C2_IFE=C2_IFE, C3_IFE=C3_IFE, C4_IFE=C4_IFE,
                          G_OUT=G_OUT, G_IN=G_IN)

    @staticmethod
    def _ensure_BNC(pc: torch.Tensor) -> torch.Tensor:
                                                
        if pc.dim() == 3 and pc.size(1) <= 16 and pc.size(2) > pc.size(1):
            pc = pc.transpose(1, 2).contiguous()
        return pc

    @staticmethod
    def _break(pc: torch.Tensor):
        xyz = pc[..., :3].contiguous()
        feat = pc[..., 3:].transpose(1, 2).contiguous() if pc.size(-1) > 3 else None
        return xyz, feat

    def forward(self, pointcloud, normals: Optional[torch.Tensor] = None) -> torch.Tensor:
                                
        xyz, normals0, _ = parse_pointcloud_inputs(pointcloud, normals, require_normals=True)

                              
        if self.use_gie:
            f0_geo = self.gie(xyz, xyz, normals=normals0)                             
        else:
                                    
            B, N, _ = xyz.shape
            C0_geo = int(self._dims.get('C0_geo', 15)) if hasattr(self, '_dims') else 15
            f0_geo = torch.zeros(B, C0_geo, N, device=xyz.device, dtype=normals0.dtype)
                                          
        f0_29 = torch.cat([f0_geo, normals0], dim=1)                   
        feat1 = self.gie_proj_29to72(f0_29)                      

                        
        xyz1, f1_cat, f1_ife, n1, idx1 = self.stage1(xyz, feat1, normals=normals0)
        xyz2, f2_cat, f2_ife, n2, idx2 = self.stage2(xyz1, f1_cat, normals=n1)

                                                         
        xyz3, f3_cat, f3_ife, n3, idx3 = self.stage3(xyz2, f2_cat, normals=n2)
        xyz4, f4_cat, f4_ife, n4, idx4 = self.stage4(xyz3, f3_cat, normals=n3)

                                            
                                                   
        f1_on2 = pointops.gathering(f1_cat, idx2.to(torch.int))
        f1_on3 = pointops.gathering(f1_on2, idx3.to(torch.int))
        f1_on4 = pointops.gathering(f1_on3, idx4.to(torch.int))

                                                   
        f2_on3 = pointops.gathering(f2_cat, idx3.to(torch.int))
        f2_on4 = pointops.gathering(f2_on3, idx4.to(torch.int))

                                                   
        f3_on4 = pointops.gathering(f3_cat, idx4.to(torch.int))

                                 

                                                  
        f14_cat_new = torch.cat([f1_on4, f2_on4, f3_on4, f4_cat], dim=1)

                          
        gfeat = self.global_mlp(f14_cat_new)                                         
        gmax = gfeat.max(dim=-1)[0]
        gmean = gfeat.mean(dim=-1)
        g = torch.cat([gmax, gmean], dim=1)                                     

                             
        feat = self.pre_logits_mlp(g)
        logits = self.logits(feat)                                            
        return logits



