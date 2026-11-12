# pattern from: https://github.com/vllm-project/vllm/pull/51540
# Packed variable-length sequences: the sequence lengths are recovered from the GPU cu_seqlens with
# .tolist() to split the packed batch, although the CPU already had them.
# fixed: use the lengths the CPU already has
import random, torch
from _common import D, mlp, STEPS
W = 1024
net = mlp(W)
opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
random.seed(0)
lengths = [random.randrange(64, 512) for _ in range(16)]          # known on the CPU (from the data loader)
cu_seqlens = torch.tensor([0] + lengths, device=D).cumsum(0)
x = torch.randn(sum(lengths), W, device=D)
for step in range(STEPS):
    h = net(x)
    seq_lens = lengths
    pooled = torch.stack([s.mean(0) for s in h.split(seq_lens)])
    loss = pooled.square().mean() + h.square().mean()
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
