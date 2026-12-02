"""Dilated causal temporal convolutional network (Bai, Kolter & Koltun 2018).

Causality
---------
A causal conv only looks backwards: the output at step t depends on inputs
x_{t-r+1}..x_t, never x_{t+1}. Conv1d pads symmetrically, so we pad
(k - 1) * d zeros on the left only (by padding both sides and chopping the
right-hand overhang). tests/test_tstcc.py checks that the gradient of output t
with respect to every future input is exactly zero.

Receptive field (by hand)
-------------------------
A conv with kernel size k and dilation d reaches (k - 1) * d steps further back
than its input. Each residual block stacks two such convs at the same dilation,
so it adds 2 (k - 1) d. Stacking blocks with dilations d_1..d_L:

    RF = 1 + 2 (k - 1) * sum_l d_l

Default: k = 2, dilations (1, 2, 4, 8)
    RF = 1 + 2 * 1 * (1 + 2 + 4 + 8) = 1 + 30 = 31  >= 30   -> covers the window.

Counterexamples worth knowing:
    k = 2, dilations (1, 2, 4)      RF = 1 + 2 * 7  = 15   (only half the window)
    k = 3, dilations (1, 2, 4)      RF = 1 + 4 * 7  = 29   (misses day 1 by one)
    k = 3, dilations (1, 2, 4, 8)   RF = 1 + 4 * 15 = 61   (covers it, but half the
                                                           field is left padding)
The residual 1x1 shortcut adds nothing to the receptive field.
"""
import torch
from torch import nn


def receptive_field(kernel_size, dilations, convs_per_block=2):
    return 1 + convs_per_block * (kernel_size - 1) * sum(dilations)


class CausalConv1d(nn.Conv1d):
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        self.left_pad = (kernel_size - 1) * dilation
        super().__init__(in_ch, out_ch, kernel_size, dilation=dilation, padding=0)

    def forward(self, x):                      # x: (B, C, T)
        return super().forward(nn.functional.pad(x, (self.left_pad, 0)))


class TemporalBlock(nn.Module):
    """Two causal dilated convs + ReLU + channel (spatial) dropout, with a residual shortcut.

    Dropout1d zeroes whole channels rather than single entries: neighbouring
    time steps are highly correlated, so per-entry dropout is weak regularization
    for convs (and its per-entry Bernoulli draws dominated CPU step time here).
    """

    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(in_ch, out_ch, kernel_size, dilation), nn.ReLU(), nn.Dropout1d(dropout),
            CausalConv1d(out_ch, out_ch, kernel_size, dilation), nn.ReLU(), nn.Dropout1d(dropout),
        )
        self.shortcut = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return torch.relu(self.net(x) + self.shortcut(x))


class TCN(nn.Module):
    """(B, C_in, T) -> (B, hidden, T); output t sees inputs t - RF + 1 .. t."""

    def __init__(self, in_ch, hidden=32, kernel_size=2, dilations=(1, 2, 4, 8), dropout=0.1):
        super().__init__()
        chans = [in_ch] + [hidden] * len(dilations)
        self.blocks = nn.Sequential(*[
            TemporalBlock(chans[i], chans[i + 1], kernel_size, d, dropout)
            for i, d in enumerate(dilations)])
        self.receptive_field = receptive_field(kernel_size, dilations)

    def forward(self, x):
        return self.blocks(x)
