# common pattern (no single issue): clip_grad_norm_ with error_if_nonfinite=True reads the norm on
# the CPU every step.
# expect: clip-grad-check
import torch
from _common import D, mlp, STEPS
B, W = 512, 1024
net = mlp(W, depth=6)
opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
x = torch.randn(B, W, device=D)
for step in range(STEPS):
    loss = net(x).square().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)  # SYNC
    opt.step(); opt.zero_grad(set_to_none=True)
