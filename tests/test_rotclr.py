"""CPU checks for RotCLR (cifar_ssl/pretrain_rotclr.py)."""
import argparse
import copy
import math
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cifar_ssl import pretrain_rotclr as rc

b9 = rc.b9


def naive_loss(projections, t):
    """Multi-positive NT-Xent written as a loop over anchors."""
    n, v = projections[0].size(0), len(projections)
    z = F.normalize(torch.cat(projections), dim=1)
    ids = list(range(n)) * v
    total = 0.0
    for a in range(v * n):
        others = [k for k in range(v * n) if k != a]
        denom = torch.logsumexp(torch.stack([z[a] @ z[k] / t for k in others]), 0)
        pos = [k for k in others if ids[k] == ids[a]]
        total += -sum((z[a] @ z[p] / t - denom) for p in pos) / len(pos)
    return total / (v * n)


class LossTest(unittest.TestCase):
    def test_two_views_equal_report_nt_xent(self):
        torch.manual_seed(0)
        z1, z2 = torch.randn(6, 8), torch.randn(6, 8)
        self.assertAlmostEqual(rc.multi_positive_nt_xent([z1, z2], 0.5).item(),
                               b9.nt_xent(z1, z2, 0.5).item(), places=5)

    def test_five_views_match_loop(self):
        torch.manual_seed(1)
        zs = [torch.randn(4, 8) for _ in range(5)]
        self.assertAlmostEqual(rc.multi_positive_nt_xent(zs, 0.5).item(),
                               naive_loss(zs, 0.5).item(), places=4)


class ViewsTest(unittest.TestCase):
    def test_dataset_and_rotation(self):
        cifar = [(Image.new("RGB", (32, 32), (120, 60, 30)), 3)]
        self.assertEqual(len(rc.ViewsDataset(cifar, 3)[0]), 5)
        views = [torch.arange(16.).view(1, 1, 4, 4).clone() for _ in range(5)]
        out = rc.rotate_extra_views(views)
        self.assertTrue(torch.equal(out[0], views[0]) and torch.equal(out[1], views[1]))
        for k in range(3):
            self.assertTrue(torch.equal(out[2 + k], torch.rot90(views[0], k + 1, dims=(2, 3))))


class StepTest(unittest.TestCase):
    def test_zero_rot_views_matches_report_simclr_step(self):
        torch.manual_seed(0)
        model = b9.SimCLR()
        ref = copy.deepcopy(model)
        g = torch.Generator().manual_seed(0)
        first, second = torch.rand(4, 3, 32, 32, generator=g), torch.rand(4, 3, 32, 32, generator=g)
        args = argparse.Namespace(temperature=0.5)
        rc.train_step(model, [first, second], b9.LARS(model.parameters(), lr=0.5),
                      torch.amp.GradScaler("cuda", enabled=False), args, torch.device("cpu"), False)
        opt = b9.LARS(ref.parameters(), lr=0.5)
        opt.zero_grad()
        z1, z2 = ref(first, second)
        b9.nt_xent(z1, z2, 0.5).backward()
        opt.step()
        for (name, a), b in zip(model.named_parameters(), ref.parameters()):
            self.assertTrue(torch.allclose(a, b, atol=1e-6), name)

    def test_five_view_step(self):
        torch.manual_seed(0)
        model = b9.SimCLR()
        views = [torch.rand(4, 3, 32, 32) for _ in range(5)]
        loss = rc.train_step(model, views, b9.LARS(model.parameters(), lr=0.5),
                             torch.amp.GradScaler("cuda", enabled=False),
                             argparse.Namespace(temperature=0.5), torch.device("cpu"), False)
        self.assertTrue(math.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
