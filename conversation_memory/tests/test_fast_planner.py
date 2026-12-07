"""fast_planner.forward computes what the planner's own forward pass does, to float32 rounding."""

import torch

from xcps.models.planner import EgoTrajectoryPredictor

from xtalk import fast_planner


def test_same_outputs_as_the_original_forward():
    torch.manual_seed(0)
    net = EgoTrajectoryPredictor().eval()  # random weights: the rewrite must hold for any
    ego, agents = torch.randn(16, 20, 5), torch.randn(16, 19, 20, 5) * 3
    agents[:, 12:] = 0  # empty slots, as the planner's input has them
    with torch.no_grad():
        fast = fast_planner.forward(net, ego, agents)
        slow = fast_planner.ORIGINAL_FORWARD(net, ego, agents)
    assert fast_planner.ORIGINAL_FORWARD is not fast_planner.forward
    assert torch.allclose(fast[0], slow[0], atol=1e-5)
    assert fast[1].shape == slow[1].shape == (16, 5, 5, 19, 20)
    assert torch.allclose(fast[1], slow[1], atol=1e-6)
