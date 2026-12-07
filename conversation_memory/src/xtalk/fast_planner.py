"""The planner's attention, computed without its 125 MB intermediate tensors.

`EgoTrajectoryPredictor.forward` (xcps.models.planner) scores every agent step against the ego
query feature by feature. Each feature's key is `Linear(1, H)` of one number x, so
key = x * w + c, and the forward pass builds `[B, 5, 19, 20, 128]` tensors twice per feature
(about 31 million floats at the attribution's batch of 128) only to sum them away. Planner calls
are almost all of an attribution's time (about 65 s of 68 s on a nuPlan frame).

The same quantities in closed form, for query q:
    score[a, t]  = (x[a, t] * (q . w) + q . c) / sqrt(H)
    context      = w * sum_at(softmax(score)[a, t] * x[a, t]) + c      (the weights sum to 1)
Every prediction step has the same query (the original repeats it), so its scores and context
are computed once and repeated. The weights, the outputs and their layout are the original's;
results agree with it to float32 rounding. `install()` puts it in place of the original's
`forward`; the X-CPS package itself (`external/xcps-shared`) is left as it is.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def forward(self, ego_hist, agent_data):
    B, A, T, feat_dim = agent_data.shape
    P = self.pred_steps

    _, (h_ego, _) = self.ego_encoder(ego_hist)
    ego_context = h_ego[-1]  # [B, H]
    query = self.query_proj(ego_context)  # [B, H]
    scale = self.hidden_dim**0.5

    weights, contexts = [], []
    for f in range(feat_dim):
        projection = self.key_proj_per_feat[f]
        w, c = projection.weight[:, 0], projection.bias  # [H], [H]
        x = agent_data[..., f]  # [B, A, T]
        score = (x * (query @ w)[:, None, None] + (query @ c)[:, None, None]) / scale
        weight = F.softmax(score.reshape(B, A * T), dim=-1).reshape(B, A, T)
        weights.append(weight)
        contexts.append((weight * x).sum(dim=(1, 2))[:, None] * w + c)  # [B, H]

    all_attn_context = torch.stack(contexts, dim=1).sum(dim=1)  # [B, H]
    all_attn_context = all_attn_context.unsqueeze(1).repeat(1, P, 1)  # [B, pred_steps, H]
    attn_weights = torch.stack(weights, dim=1).unsqueeze(1).repeat(1, P, 1, 1, 1)  # [B,P,F,A,T]

    ego_context_exp = ego_context.unsqueeze(1).repeat(1, P, 1)
    combined = torch.cat([all_attn_context, ego_context_exp], dim=-1)  # [B, pred_steps, 2H]
    decoder_out, _ = self.decoder(combined, ego_context.unsqueeze(0))
    pred_traj = self.output_layer(decoder_out)  # [B, pred_steps, 2]
    return pred_traj, attn_weights, agent_data


from xcps.models.planner import EgoTrajectoryPredictor  # noqa: E402

ORIGINAL_FORWARD = EgoTrajectoryPredictor.forward  # X-CPS's own, for comparison (tests)


def install() -> None:
    """Make every planner (loaded or not) use `forward` above (idempotent)."""
    EgoTrajectoryPredictor.forward = forward
