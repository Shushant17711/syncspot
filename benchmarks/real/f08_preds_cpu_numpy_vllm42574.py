# pattern from: https://github.com/vllm-project/vllm/pull/42574
# Results copied to the CPU with a blocking .cpu().numpy() every step (here: predictions kept for an
# accuracy metric).
# fixed: keep predictions on the GPU, copy once at the end
import numpy as np, torch, torch.nn.functional as F
from _common import D, mlp, STEPS
B, W, C = 1024, 1024, 10
net = mlp(W)
head = torch.nn.Linear(W, C).to(D)
opt = torch.optim.AdamW([*net.parameters(), *head.parameters()], lr=1e-4)
x = torch.randn(B, W, device=D)
y = torch.randint(0, C, (B,), device=D)
preds = []
for step in range(STEPS):
    logits = head(net(x))
    preds.append(logits.argmax(1))
    loss = F.cross_entropy(logits, y)
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
acc = float((torch.cat(preds) == y.repeat(len(preds))).float().mean())
