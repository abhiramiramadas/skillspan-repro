"""Slanted-triangular schedule matches the AllenNLP/MaChAmp formula for 2 groups."""
import torch

from skillspan.train import SlantedTriangular


def test_two_group_schedule():
    a, b = torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([{"params": [a], "lr": 1e-4 * 0.38}, {"params": [b], "lr": 1e-4}])
    S, E = 100, 20
    sch = SlantedTriangular(opt, 2, E, S, cut_frac=0.2, ratio=32)
    assert sch.trainable_groups(0) == 1 and sch.trainable_groups(1) == 2
    sch.set(0, 0); assert abs(opt.param_groups[1]["lr"] - 1e-4 / 32) < 1e-12
    sch.set(0, 20); assert abs(opt.param_groups[1]["lr"] - 1e-4) < 1e-12   # peak of epoch-1 triangle
    sch.set(1, 0); assert abs(opt.param_groups[1]["lr"] - 1e-4 / 32) < 1e-12  # new triangle
    peak_step = int(0.2 * (E - 1) * S)                                     # cut of the main triangle
    sch.set(1 + peak_step // S, peak_step % S)
    assert abs(opt.param_groups[1]["lr"] - 1e-4) < 1e-12
    assert abs(opt.param_groups[0]["lr"] - 0.38e-4) < 1e-12
