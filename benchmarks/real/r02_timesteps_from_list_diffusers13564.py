# pattern from: https://github.com/huggingface/diffusers/pull/13564
# Diffusion training: the timesteps for the batch are built as a Python list and turned into a GPU
# tensor every step with torch.tensor(list, device="cuda").
# expect: tensor-from-python
import random, torch
from _common import D, mlp, STEPS
B, W = 512, 1024
net = mlp(W)
opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
alphas = torch.linspace(0.9999, 0.98, 1000, device=D).cumprod(0)
x0 = torch.randn(B, W, device=D)
for step in range(STEPS):
    noise = torch.randn_like(x0)
    t = torch.tensor([random.randrange(1000) for _ in range(B)], device=D)  # SYNC
    a = alphas[t].unsqueeze(1)
    xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
    loss = (net(xt) - noise).square().mean()
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
