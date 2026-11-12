# common pattern (no single issue): each batch comes from normal (pageable) CPU memory and is copied
# to the GPU with a blocking .to(device).
# fixed: pinned memory (what DataLoader(pin_memory=True) gives) and non_blocking=True
import torch
from _common import D, mlp, STEPS
B, W = 2048, 1024
net = mlp(W, depth=6)
opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
batches = [torch.randn(B, W).pin_memory() for _ in range(4)]
for step in range(STEPS):
    x = batches[step % 4].to(D, non_blocking=True)
    loss = net(x).square().mean()
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
