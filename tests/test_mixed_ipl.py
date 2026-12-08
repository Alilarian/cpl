"""
Consistency checks for MixedIPL (research/algs/ipl_iql.py), the IPL-IQL baseline trained on
MixedFeedbackBuffer's named choice-set sub-batches.

1. K=2, hard labels: the top-one cross-entropy equals binary IPL's BCE-with-logits on S_1 - S_0, and a full
   MixedIPL step reproduces a line-by-line port of the reference IPL_IQL.train_step
   (baselines/inverse-preference-learning-main/research/algs/ipl_iql.py, empty replay) -- same data, same init.
2. A zero-padded component (a `horizon` field) is rejected, so padding can never reach a score or an update.
3. An identical E-stop prefix cancels from the choice log odds, leaving gamma ** n_shared times the suffix.
4. Final successor / terminal handling, and the error that names the dataset and field when a required
   successor is missing.
5. Choice weights are applied once, after the component means; K and T may differ per component; the value
   net and actor pool every transition of every candidate; critic, value and actor all update.

Self-contained (synthetic obs/action), so it runs anywhere torch is installed.

Run with:  pytest tests/test_mixed_ipl.py -v
"""

import copy

import gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from research.algs.ipl_iql import MixedIPL, build_transitions, choice_cross_entropy
from research.algs.piql import iql_loss
from research.networks.base import ActorCriticValuePolicy
from research.networks.mlp import ContinuousMLPActor, ContinuousMLPCritic, MLPValue

OBS_DIM, ACT_DIM = 8, 3


def make_model(seed=0, **alg_kwargs):
    torch.manual_seed(seed)
    model = MixedIPL(
        gym.spaces.Box(low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32),
        gym.spaces.Box(low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32),
        network_class=ActorCriticValuePolicy,
        dataset_class=None,
        network_kwargs=dict(
            actor_class=ContinuousMLPActor,
            actor_kwargs=dict(dropout=0.0, output_act=torch.nn.Tanh),
            critic_class=ContinuousMLPCritic,
            critic_kwargs=dict(ensemble_size=2),
            value_class=MLPValue,
            value_kwargs=dict(ensemble_size=1),
            hidden_layers=[32, 32],
        ),
        optim_class=torch.optim.Adam,
        optim_kwargs=dict(lr=3e-4),
        device="cpu",
        **alg_kwargs,
    )
    model.setup_optimizers()
    return model


def make_batch(K, T, B=5, seed=0, variable_label=False):
    g = torch.Generator().manual_seed(seed)
    return {
        "obs": torch.randn(B, K, T, OBS_DIM, generator=g),
        "action": torch.rand(B, K, T, ACT_DIM, generator=g) * 2 - 1,
        "label": torch.randint(0, K, (B,), generator=g) if variable_label else torch.zeros(B),
    }


def flat_params(model):
    return torch.cat([p.detach().flatten() for p in model.network.parameters()])


def reference_ipl_step(model, batch, step, chi2_coeff, discount=0.99):
    """Port of IPL_IQL.train_step (feedback batch only, empty replay), run on `model`'s own networks and optimizers.
    `batch` is a pairwise (B, 2, T, ...) choice set: arm 0 is the reference's sigma^(1), arm 1 is sigma^(2), and
    label y = 1 means sigma^(2) is preferred (= chosen index 1)."""
    obs_1, obs_2 = batch["obs"][:, 0], batch["obs"][:, 1]
    action_1, action_2 = batch["action"][:, 0], batch["action"][:, 1]
    B_fb, S_fb = obs_1.shape[:2]
    S_fb -= 1  # subtract one for the next_obs offset
    flat = lambda x: x.reshape(B_fb * S_fb, -1)
    obs = torch.cat([flat(obs_1[:, :-1]), flat(obs_2[:, :-1])], dim=0)
    action = torch.cat([flat(action_1[:, :-1]), flat(action_2[:, :-1])], dim=0)
    next_obs = torch.cat([flat(obs_1[:, 1:]), flat(obs_2[:, 1:])], dim=0)
    disc = discount * torch.ones(obs.shape[0])

    obs = model.network.encoder(obs)
    with torch.no_grad():
        next_obs = model.network.encoder(next_obs)

    with torch.no_grad():
        target_qs = model.target_network.critic(obs, action)
        target_q = torch.min(target_qs, dim=0)[0]
    vs = model.network.value(obs)
    v_loss = iql_loss(vs, target_q.expand(vs.shape[0], -1), model.expectile).mean()
    model.optim["value"].zero_grad(set_to_none=True)
    v_loss.backward()
    model.optim["value"].step()

    qs = model.network.critic(obs, action)
    with torch.no_grad():
        next_vs = model.network.value(next_obs)
        next_v = torch.mean(next_vs, dim=0, keepdim=True)
    reward = qs - disc * next_v
    E = reward.shape[0]
    r1, r2 = torch.split(reward, [B_fb * S_fb, B_fb * S_fb], dim=1)
    r1, r2 = r1.view(E, B_fb, S_fb), r2.view(E, B_fb, S_fb)
    logits = r2.sum(dim=2) - r1.sum(dim=2)
    labels = batch["label"].float().unsqueeze(0).expand(E, -1)
    q_loss = torch.nn.BCEWithLogitsLoss(reduction="none")(logits, labels).mean()
    chi2_loss = chi2_coeff * (reward**2).mean()
    model.optim["critic"].zero_grad(set_to_none=True)
    (q_loss + chi2_loss).backward()
    model.optim["critic"].step()

    with torch.no_grad():
        adv = target_q - model.network.value(obs).mean(dim=0)
        exp_adv = torch.clamp(torch.exp(adv / model.beta), max=model.clip_score)
    dist = model.network.actor(obs)
    actor_loss = (exp_adv * torch.nn.functional.mse_loss(dist, action, reduction="none").sum(dim=-1)).mean()
    model.optim["actor"].zero_grad(set_to_none=True)
    actor_loss.backward()
    model.optim["actor"].step()

    if step % model.target_freq == 0:  # the reference soft-updates every parameter of the target network
        with torch.no_grad():
            for param, target_param in zip(model.network.parameters(), model.target_network.parameters()):
                target_param.data.copy_(model.tau * param.data + (1 - model.tau) * target_param.data)
    return dict(q_loss=q_loss.item(), chi2_loss=chi2_loss.item(), v_loss=v_loss.item(), actor_loss=actor_loss.item())


# ---------------------------------------------------------------------------------------------------- 1. reference


@pytest.mark.parametrize("label", [0, 1])
def test_k2_choice_loss_is_binary_ipl_bce(label):
    scores = torch.randn(2, 6, 2)  # (E, B, K)
    y = torch.full((6,), label)
    loss, _ = choice_cross_entropy(scores, y)
    logits = scores[..., 1] - scores[..., 0]  # reference: r2.sum - r1.sum
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")(logits, y.float().unsqueeze(0).expand_as(logits)).mean()
    assert torch.allclose(loss, bce, atol=1e-6)


def test_k2_step_matches_reference_ipl_iql():
    kwargs = dict(expectile=0.75, beta=0.3333, reward_reg_coef=3.0, tau=0.005, rl_discount=0.99)
    ours, ref = make_model(**kwargs), make_model(**kwargs)
    assert torch.equal(flat_params(ours), flat_params(ref))

    for step in range(4):
        batch = make_batch(K=2, T=9, B=6, seed=step, variable_label=True)
        metrics = ours.train_step({"pref": batch}, step, 100)
        expected = reference_ipl_step(ref, batch, step, chi2_coeff=3.0)
        for key in ("q_loss", "chi2_loss", "v_loss", "actor_loss"):
            assert np.isclose(metrics[key], expected[key], rtol=1e-5, atol=1e-6), (step, key)
    assert torch.allclose(flat_params(ours), flat_params(ref), rtol=1e-4, atol=1e-6)
    for tp_ours, tp_ref in zip(ours.target_network.critic.parameters(), ref.target_network.critic.parameters()):
        assert torch.allclose(tp_ours, tp_ref, rtol=1e-4, atol=1e-6)


# ---------------------------------------------------------------------------------------------------- 2. padding


def test_zero_padded_components_are_rejected():
    model = make_model()
    batch = make_batch(K=2, T=9, B=4, seed=3)
    batch["horizon"] = torch.tensor([3, 6, 9, 4], dtype=torch.int32)
    before = flat_params(model).clone()
    with pytest.raises(AssertionError, match="zero-padded"):
        model.train_step({"padded": batch}, 0, 10)
    assert torch.equal(flat_params(model), before)


# ---------------------------------------------------------------------------------------------------- 3. e-stop prefix


def test_identical_prefix_cancels_from_choice_log_odds():
    gamma, T, n_shared = 0.9, 10, 4
    model = make_model(component_discounts={"cum_estop": gamma})
    batch = make_batch(K=2, T=T, B=3, seed=7)
    # Arms share steps 0..n_shared (obs) and actions 0..n_shared-1, so transitions 0..n_shared-1 are identical.
    batch["obs"][:, 1, : n_shared + 1] = batch["obs"][:, 0, : n_shared + 1]
    batch["action"][:, 1, :n_shared] = batch["action"][:, 0, :n_shared]

    def log_odds(b):
        comp = model._component_transitions("cum_estop", b)
        with torch.no_grad():
            z = model.network.encoder(comp["obs"])
            nxt = model.network.value(model.network.encoder(comp["next_obs"])).mean(0, keepdim=True)
            r_hat = model.network.critic(z, comp["action"]) - comp["bootstrap"].unsqueeze(0) * nxt
            scores = model._component_scores(comp, r_hat)  # (E, B, K)
        return scores[..., 0] - scores[..., 1]

    full = log_odds(batch)
    suffix = {k: (v[:, :, n_shared:] if v.dim() == 4 else v) for k, v in batch.items()}
    suffix_only = log_odds(suffix)  # discount restarts at the suffix origin
    assert torch.allclose(full, gamma**n_shared * suffix_only, rtol=1e-4, atol=1e-6)


def test_segment_discount_is_separate_from_rl_discount():
    batch = make_batch(K=2, T=6, B=2, seed=2)
    tr = build_transitions(batch["obs"], batch["action"], rl_discount=0.99, segment_discount=0.5)
    assert torch.allclose(tr["time_weight"], 0.5 ** torch.arange(5.0))
    assert torch.all(tr["bootstrap"] == 0.99)


# ---------------------------------------------------------------------------------------------------- 4. successors


def test_final_successor_gives_t_transitions_and_is_used_for_the_last_step():
    batch = make_batch(K=2, T=6, B=3, seed=4)
    last = torch.randn(3, 2, OBS_DIM)
    tr = build_transitions(batch["obs"], batch["action"], 0.99, next_obs_last=last)
    assert tr["obs"].shape[2] == 6
    assert torch.equal(tr["next_obs"][:, :, -1], last)
    assert torch.equal(tr["next_obs"][:, :, :-1], batch["obs"][:, :, 1:])


def test_missing_required_successor_names_dataset_and_field():
    model = make_model(final_transition_components=["cum_estop"])
    batch = make_batch(K=2, T=5, B=2)
    with pytest.raises(ValueError, match=r"cum_estop.*next_obs_last"):
        model.train_step({"cum_estop": batch}, 0, 10)
    batch["next_obs_last"] = torch.randn(2, 2, OBS_DIM)
    metrics = model.train_step({"cum_estop": batch}, 0, 10)
    assert metrics["transitions"] == 2 * 2 * 5  # all T steps are used


def test_terminal_zeroes_the_bootstrap():
    batch = make_batch(K=2, T=5, B=2)
    terminal = torch.zeros(2, 2, 5)
    terminal[0, :, 1] = 1.0  # step 1 of row 0 ends in a true terminal
    tr = build_transitions(batch["obs"], batch["action"], 0.99, terminal=terminal)
    assert torch.all(tr["bootstrap"][0, :, 1] == 0.0) and torch.all(tr["bootstrap"][0, :, 0] == 0.99)
    assert torch.all(tr["bootstrap"][1] == 0.99)

    model = make_model()
    b = make_batch(K=2, T=5, B=3, seed=9)
    b["terminal"] = torch.ones(3, 2, 5)
    metrics = model.train_step({"pref": b}, 0, 10)
    assert np.isclose(metrics["reward"], metrics["q"], rtol=1e-5)  # r_hat = Q when nothing bootstraps


# ---------------------------------------------------------------------------------------------------- 5. mixing


def test_weights_are_applied_once_after_component_means_and_k_t_may_differ():
    weights = {"scalar_window": 0.9, "demo": 0.1}
    mixed = make_model(component_weights=weights)
    rating = make_batch(K=3, T=6, B=7, seed=1, variable_label=True)
    demo = make_batch(K=9, T=12, B=3, seed=2)
    singles = {}
    for name, b in (("scalar_window", rating), ("demo", demo)):
        solo = make_model(component_weights={name: 1.0})
        singles[name] = solo.validation_step({name: b})[f"{name}_choice_loss"]
    logs = mixed.validation_step({"scalar_window": rating, "demo": demo})
    assert np.isclose(logs["scalar_window_choice_loss"], singles["scalar_window"], rtol=1e-5)
    assert np.isclose(logs["demo_choice_loss"], singles["demo"], rtol=1e-5)
    expected = 0.9 * singles["scalar_window"] + 0.1 * singles["demo"]
    assert np.isclose(logs["choice_loss"], expected, rtol=1e-5)


def test_mixed_step_pools_every_candidate_transition_and_updates_all_networks():
    model = make_model(component_weights={"scalar_window": 0.9, "demo": 0.1})
    before = {k: copy.deepcopy(getattr(model.network, k).state_dict()) for k in ("actor", "critic", "value")}
    target_before = copy.deepcopy(model.target_network.critic.state_dict())
    batch = {
        "scalar_window": make_batch(K=3, T=6, B=7, seed=1, variable_label=True),
        "demo": make_batch(K=9, T=12, B=3, seed=2),
    }
    for step in range(3):
        metrics = model.train_step(batch, step, 10)
        assert all(np.isfinite(v) for v in metrics.values()), metrics
    n_rating, n_demo = 7 * 3 * 5, 3 * 9 * 11
    assert metrics["scalar_window_transitions"] == n_rating and metrics["demo_transitions"] == n_demo
    assert metrics["transitions"] == n_rating + n_demo
    for key, state in before.items():
        after = getattr(model.network, key).state_dict()
        assert any(not torch.equal(state[k], after[k]) for k in state), f"{key} did not update"
    target_after = model.target_network.critic.state_dict()
    assert any(not torch.equal(target_before[k], target_after[k]) for k in target_before), "target critic did not move"
    assert 0.0 <= metrics["demo_choice_accuracy"] <= 1.0


def test_tied_scores_are_not_counted_as_correct():
    scores = torch.zeros(2, 4, 3)
    _, acc = choice_cross_entropy(scores, torch.zeros(4, dtype=torch.long))
    assert acc.item() == 0.0
