# common pattern (no single issue): the running loss is accumulated with loss.item() every step.
# fixed: accumulate on the GPU, read once per log line
import torch
from _common import D, mlp, STEPS
B, W = 512, 1024
net = mlp(W, depth=6)
opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
x = torch.randn(B, W, device=D)
total = torch.zeros((), device=D)
for step in range(STEPS):
    loss = net(x).square().mean()
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    total += loss.detach()
    if step % 20 == 19:
        print(f"step {step}: loss {total.item() / 20:.4f}"); total.zero_()
