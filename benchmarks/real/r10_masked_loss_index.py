# common pattern (no single issue): the loss is taken over a boolean-mask selection of the tokens,
# whose size only the GPU knows.
# expect: mask-index
import torch, torch.nn.functional as F
from _common import D, mlp, STEPS
B, T, W, V = 8, 256, 512, 1000
net = mlp(W)
head = torch.nn.Linear(W, V).to(D)
opt = torch.optim.AdamW([*net.parameters(), *head.parameters()], lr=1e-4)
x = torch.randn(B, T, W, device=D)
y = torch.randint(0, V, (B, T), device=D)
mask = torch.rand(B, T, device=D) > 0.1
for step in range(STEPS):
    logits = head(net(x))
    loss = F.cross_entropy(logits[mask], y[mask])  # SYNC
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
