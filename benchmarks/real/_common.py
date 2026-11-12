"""Shared pieces for the reproducers: a small transformer-ish block that gives the GPU real work."""
import torch, torch.nn as nn

D = "cuda"
torch.manual_seed(0)


def mlp(width=1024, depth=4):
    layers = []
    for _ in range(depth):
        layers += [nn.Linear(width, width), nn.GELU()]
    return nn.Sequential(*layers).to(D)


STEPS = int(__import__("os").environ.get("BENCH_STEPS", 40))
