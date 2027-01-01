import torch
from torch import nn
import torch.nn.functional as F

class PatchEmbed(nn.Module):
    """Cut the image into patches and turn each one into a vector (token)."""
    def __init__(self, img_size=32, patch=4, dim=192):
        super().__init__()
        self.num_patches = (img_size // patch) ** 2                    # 8 x 8 = 64
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)

    def forward(self, x):                        # (B, 3, 32, 32)
        x = self.proj(x)                         # (B, dim, 8, 8)
        return x.flatten(2).transpose(1, 2)      # (B, 64, dim)

def attention(q, k, v):
    """Written out for learning. The test checks it against PyTorch's fast version."""
    scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5   # how well each query matches each key
    weights = scores.softmax(dim=-1)                        # each row sums to 1
    return weights @ v                                      # weighted mix of values

class SelfAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)     # each is (B, heads, N, head_dim)
        out = F.scaled_dot_product_attention(q, k, v)   # same math as attention(), but faster
        return self.proj(out.transpose(1, 2).reshape(B, N, C))

class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(),
                                 nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))         # patches exchange information
        return x + self.mlp(self.norm2(x))       # each patch is processed on its own
# change
class ConvStem(nn.Module):
    def __init__(self, dim=192):
        super().__init__()
        self.num_patches = 64
        self.net = nn.Sequential(
            nn.Conv2d(3, dim // 2, 3, 2, 1, bias=False), nn.BatchNorm2d(dim // 2), nn.GELU(),
            nn.Conv2d(dim // 2, dim, 3, 2, 1, bias=False), nn.BatchNorm2d(dim), nn.GELU(),
            nn.Conv2d(dim, dim, 1))

    def forward(self, x):
        return self.net(x).flatten(2).transpose(1, 2)

class ViT(nn.Module):
    def __init__(self, img_size=32, patch=4, dim=192, depth=6, heads=3, num_classes=100,conv_stem=False):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch, dim)
        self.pos = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self.patch_embed = ConvStem(dim) if conv_stem else PatchEmbed(img_size, patch, dim)

    def features(self, x):                       # used later for scoring examples
        x = self.patch_embed(x) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.norm(x).mean(dim=1)          # average over patches

    def forward(self, x):
        return self.head(self.features(x))