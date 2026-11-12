# pattern from: https://github.com/pytorch/torchtitan/pull/2440
# MoE routing: each token row gets its expert id with repeat_interleave over the per-expert counts.
# Without output_size, torch must read the total length from the GPU.
# fixed: output_size is known on the CPU (N*K routed rows)
import torch
from _common import D, mlp, STEPS
E, N, H, K = 8, 4096, 512, 2
body = mlp(H)
router = torch.nn.Linear(H, E).to(D)
experts = torch.nn.Parameter(torch.randn(E, H, device=D) * 0.02)  # per-expert scale (keeps memory small)
opt = torch.optim.AdamW([*body.parameters(), *router.parameters(), experts], lr=1e-4)
x = torch.randn(N, H, device=D)
for step in range(STEPS):
    h = body(x)
    top = router(h).topk(K, dim=-1).indices.flatten()           # (N*K,) expert per routed row
    order = top.argsort()
    counts = torch.zeros(E, dtype=torch.long, device=D).scatter_add_(0, top, torch.ones_like(top))
    expert_of_row = torch.repeat_interleave(torch.arange(E, device=D), counts, output_size=N * K)
    rows = h.repeat_interleave(K, dim=0)[order]
    out = rows * experts[expert_of_row]
    loss = out.square().mean()
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
