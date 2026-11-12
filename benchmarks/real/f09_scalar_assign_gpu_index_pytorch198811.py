# pattern from: https://github.com/pytorch/pytorch/issues/198811
# x[gpu_idx] = <python number> copies the number to the GPU with a blocking copy. Here: labels of
# padded positions set to the ignore index.
# fixed: index_fill_ takes the number directly
import torch, torch.nn.functional as F
from _common import D, mlp, STEPS
B, T, W, V = 8, 256, 512, 1000
net = mlp(W)
head = torch.nn.Linear(W, V).to(D)
opt = torch.optim.AdamW([*net.parameters(), *head.parameters()], lr=1e-4)
x = torch.randn(B, T, W, device=D)
y0 = torch.randint(0, V, (B * T,), device=D)
pad_pos = torch.randperm(B * T, device=D)[: B * T // 10]
for step in range(STEPS):
    logits = head(net(x))
    y = y0.clone()
    y.index_fill_(0, pad_pos, -100)
    loss = F.cross_entropy(logits.flatten(0, 1), y, ignore_index=-100)
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
