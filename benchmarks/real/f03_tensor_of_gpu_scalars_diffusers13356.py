# pattern from: https://github.com/huggingface/diffusers/pull/13356
# A list of GPU scalars is packed with torch.tensor(..., device): every element is read back to the
# CPU first. Here: three loss terms combined with learned weights.
# fixed: torch.stack keeps everything on the GPU (and keeps the gradient)
import torch
from _common import D, mlp, STEPS
B, W = 512, 1024
net = mlp(W)
logw = torch.nn.Parameter(torch.zeros(3, device=D))
opt = torch.optim.AdamW([*net.parameters(), logw], lr=1e-4)
x = torch.randn(B, W, device=D)
for step in range(STEPS):
    y = net(x)
    l1, l2, l3 = y.square().mean(), y.abs().mean(), (y - x).square().mean()
    terms = torch.stack([l1, l2, l3]).detach()
    weights = torch.softmax(logw, 0)
    loss = (weights * terms).sum() + l1 + l2 + l3
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
