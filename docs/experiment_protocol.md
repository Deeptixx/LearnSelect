- Model: ViT, patch 4, dim 192, depth 6, heads 3
- Training: 50 epochs, batch 512, AdamW lr 1e-3, wd 0.05, one-cycle
- Splits: 45k train / 5k val, split seed 0
- Seeds: 0, 1, 2. Budgets: 30, 40, 50, 70%
- Decisions use val only. Test is reported once, at the end.
- Recipe check (full data, seed 0, val acc): conv stem 58.6, cutout 56.5, both 58.4,
  against a 3-seed baseline of 57.2. Adoption bar was +3 points; kept the original.