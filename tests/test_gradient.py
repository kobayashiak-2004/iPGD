import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unittest

import torch
from torch import nn

from ipgd.ipgd_attack.gradient import OneHotGroup, constrained_gradient_attack


class LinearBinaryModel(nn.Module):
    def __init__(self, weights, bias=0.0):
        super().__init__()
        self.linear = nn.Linear(len(weights), 1)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([weights], dtype=torch.float32))
            self.linear.bias.fill_(bias)

    def forward(self, values):
        return self.linear(values)


class UpdateTypeTrackingTests(unittest.TestCase):
    def test_tracks_numeric_updates(self):
        result = constrained_gradient_attack(
            model=LinearBinaryModel([1.0], bias=-0.2),
            original_tensor=torch.tensor([[0.0]]),
            initial_binary=torch.tensor([0]),
            threshold=0.5,
            numerical_indices=[0],
            onehot_groups=[],
            steps=3,
            numeric_step=0.5,
            numeric_clip=3.0,
        )

        self.assertEqual(result["update_count"].item(), 1)
        self.assertEqual(result["categorical_updates"].item(), 0)
        self.assertEqual(result["numeric_updates"].item(), 1)

    def test_tracks_categorical_updates(self):
        result = constrained_gradient_attack(
            model=LinearBinaryModel([0.0, 3.0], bias=-2.0),
            original_tensor=torch.tensor([[1.0, 0.0]]),
            initial_binary=torch.tensor([0]),
            threshold=0.5,
            numerical_indices=[],
            onehot_groups=[OneHotGroup("category", 0, 2, ("a", "b"))],
            steps=3,
            numeric_step=0.5,
            numeric_clip=3.0,
        )

        self.assertEqual(result["update_count"].item(), 1)
        self.assertEqual(result["categorical_updates"].item(), 1)
        self.assertEqual(result["numeric_updates"].item(), 0)


if __name__ == "__main__":
    unittest.main()
