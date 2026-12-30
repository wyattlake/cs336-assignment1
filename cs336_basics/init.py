import torch
import math


def linear_init(x: torch.nn.Parameter):
    stdev = math.sqrt(2 / (x.size(dim=-1) + x.size(dim=-2)))
    torch.nn.init.trunc_normal_(
        x, 0, stdev, - 3 * stdev, 3 * stdev)
