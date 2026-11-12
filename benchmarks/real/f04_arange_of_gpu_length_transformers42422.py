# pattern from: https://github.com/huggingface/transformers/issues/42422
# Position ids built with torch.arange on a length that lives on the GPU (a 0-d tensor from the
# attention mask), which hides an .item().
# fixed: the length is the padded sequence length, known from the shape
import torch
from _common import D, mlp, STEPS
B, T, W = 16, 256, 512
net = mlp(W)
pos = torch.nn.Embedding(T, W).to(D)
opt = torch.optim.AdamW([*net.parameters(), *pos.parameters()], lr=1e-4)
x = torch.randn(B, T, W, device=D)
mask = torch.ones(B, T, dtype=torch.long, device=D)
for step in range(STEPS):
    h = net(x)
    length = mask.sum(1).max()
    ids = torch.arange(mask.shape[1], device=D)
    loss = net(h + pos(ids)).square().mean()
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
