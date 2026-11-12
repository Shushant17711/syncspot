# pattern from: https://github.com/NVIDIA/Megatron-LM/pull/7528
# The number of real (non-padding) tokens is read with .sum().item() to normalise the loss.
# fixed: divide by the GPU tensor
import torch, torch.nn.functional as F
from _common import D, mlp, STEPS
B, T, W, V = 8, 256, 512, 1000
net = mlp(W)
head = torch.nn.Linear(W, V).to(D)
opt = torch.optim.AdamW([*net.parameters(), *head.parameters()], lr=1e-4)
x = torch.randn(B, T, W, device=D)
y = torch.randint(0, V, (B, T), device=D)
mask = (torch.rand(B, T, device=D) > 0.1).float()
for step in range(STEPS):
    logits = head(net(x))
    per_tok = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
    n_tokens = mask.sum()
    loss = (per_tok * mask.flatten()).sum() / n_tokens
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
