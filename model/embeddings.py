import torch
import torch.nn as nn
from model.patch_embed import PatchEmbedding

class ViTEmbeddings(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3,
                 embed_dim=256, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        n = self.patch_embed.num_patches                      # 64
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):                                     
        x = self.patch_embed(x)                               
        cls = self.cls_token.expand(x.shape[0], -1, -1)       
        x = torch.cat([cls, x], dim=1)                        
        x = x + self.pos_embed                                
        return self.dropout(x)