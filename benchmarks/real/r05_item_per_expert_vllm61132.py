# pattern from: https://github.com/vllm-project/vllm/pull/61132
# Per-expert token counts read one by one with .item() in a loop; the fix reads them all at once
# with a single .tolist().
# expect: item
import torch
from _common import D, mlp, STEPS
E, N, W = 16, 4096, 1024
net = mlp(W)
router = torch.nn.Linear(W, E).to(D)
opt = torch.optim.AdamW([*net.parameters(), *router.parameters()], lr=1e-4)
x = torch.randn(N, W, device=D)
load = [0] * E
for step in range(STEPS):
    h = net(x)
    choice = router(h).argmax(-1)
    counts = torch.zeros(E, dtype=torch.long, device=D).scatter_add_(0, choice, torch.ones_like(choice))
    for e in range(E):
        load[e] += counts[e].item()  # SYNC
    loss = h.square().mean() + router(h).logsumexp(-1).mean()
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
