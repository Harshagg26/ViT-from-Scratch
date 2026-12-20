import torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=256):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2  # 64 patches
        # A conv with kernel=stride=patch_size is equivalent to
        # flattening each patch and applying a shared linear layer.
        self.proj = nn.Conv2d(in_chans, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):                # x: (B, 3, 32, 32)
        x = self.proj(x)                 # (B, 256, 8, 8)
        x = x.flatten(2).transpose(1, 2) # (B, 64, 256)
        return x