import torch
import torch.nn.functional as F
from models.vit import PatchEmbed, ViT, attention

def test_patch_embed_shape():
    assert PatchEmbed()(torch.randn(2, 3, 32, 32)).shape == (2, 64, 192)

def test_attention_matches_pytorch():
    q, k, v = (torch.randn(2, 3, 5, 8) for _ in range(3))
    assert torch.allclose(attention(q, k, v), F.scaled_dot_product_attention(q, k, v), atol=1e-5)

def test_vit_output_and_size():
    model = ViT()
    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 100)
    assert sum(p.numel() for p in model.parameters()) == 2_710_564

def test_can_overfit_tiny_batch():
    torch.manual_seed(0)
    model = ViT(dim=64, depth=2, heads=2)
    x, y = torch.randn(8, 3, 32, 32), torch.arange(8)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(100):
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1