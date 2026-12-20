import torch.nn as nn
from model.embeddings import ViTEmbeddings
from model.transformer import TransformerBlock

class ViT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=10,
                 embed_dim=256, depth=6, num_heads=8, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.embeddings = ViTEmbeddings(img_size, patch_size, in_chans, embed_dim, dropout)
        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):                  
        x = self.embeddings(x)             
        x = self.blocks(x)                 
        x = self.norm(x)
        return self.head(x[:, 0])          