import itertools
from typing import Any, Dict, List, Optional, Type

import torch
import torch.nn.functional as F

from research.networks.base import ActorCriticValuePolicy

from .off_policy_algorithm import OffPolicyAlgorithm
from .piql import iql_loss


def build_transitions(
    obs: torch.Tensor,
    action: torch.Tensor,
    rl_discount: float,
    segment_discount: float = 1.0,
    next_obs_last: Optional[torch.Tensor] = None,
    terminal: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Turns one choice-set sub-batch (B, K, T, ...) into (s, a, s') transitions.

    Without `next_obs_last` a candidate of T stored steps yields T - 1 transitions, the convention of the
    reference IPL code (it shifts obs[:, :-1] / obs[:, 1:]); the last action has no successor in the data.
    With `next_obs_last` (B, K, obs_dim), the successor of each candidate's last step, all T steps are used.

    Returns a dict:
        obs, action, next_obs : (B, K, Tt, ...) with Tt = T - 1 or T
        bootstrap : (B, K, Tt) discount on V(s'): rl_discount, and 0 where `terminal` marks a true terminal
        time_weight : (Tt,) segment_discount ** t, with t counted from the first stored step of the candidate
    `terminal` (B, K, T): terminal[..., t] = 1 iff the successor of step t is a true terminal.
    """
    B, K, T = obs.shape[:3]
    if next_obs_last is None:
        Tt = T - 1
        s, a, s_next = obs[:, :, :Tt], action[:, :, :Tt], obs[:, :, 1:]
    else:
        Tt = T
        s, a = obs, action
        s_next = torch.cat([obs[:, :, 1:], next_obs_last.unsqueeze(2)], dim=2)

    bootstrap = torch.full((B, K, Tt), rl_discount, device=obs.device, dtype=obs.dtype)
    if terminal is not None:
        bootstrap = bootstrap * (1.0 - terminal[:, :, :Tt].to(obs.dtype))

    time_weight = segment_discount ** torch.arange(Tt, device=obs.device, dtype=obs.dtype)
    return dict(obs=s, action=a, next_obs=s_next, bootstrap=bootstrap, time_weight=time_weight)


def choice_cross_entropy(scores: torch.Tensor, label: torch.Tensor):
    """
    Top-one cross-entropy over the K candidates of each record, unit logit scale, no bias on the alternatives.
    scores: (E, B, K) summed implied rewards, one slice per critic-ensemble member. label: (B,) chosen index.
    Returns (loss, accuracy): the loss is the mean over members and records (for K = 2 it is exactly the
    BCE-with-logits of binary IPL on S_1 - S_0 with y = label); accuracy counts a record only if the chosen
    candidate's ensemble-mean score is strictly the highest (ties are wrong).
    """
    E, B, K = scores.shape
    loss = F.cross_entropy(scores.reshape(E * B, K), label.repeat(E))
    with torch.no_grad():
        mean_scores = scores.mean(dim=0)
        chosen = mean_scores.gather(1, label.unsqueeze(1)).squeeze(1)
        others = mean_scores.scatter(1, label.unsqueeze(1), float("-inf")).max(dim=1)[0]
        accuracy = (chosen > others).float().mean()
    return loss, accuracy


class MixedIPL(OffPolicyAlgorithm):
    """
    IPL with IQL (Hejna & Sadigh 2023, Algorithm 2; reference: baselines/inverse-preference-learning-main
    research/algs/ipl_iql.py) trained jointly on named choice-set sub-batches from
    research.datasets.mixed_buffer.MixedFeedbackBuffer -- the IPL sibling of MixedCPL / MixedPIQL:

        {"scalar_window": {"obs": (B1, K1, T1, d), "action": ..., "label": (B1,)},
         "demo":          {"obs": (B2, K2, T2, d), "action": ..., "label": (B2,)}}

    There is no reward network. The critic is fit directly on the choices through the implied reward

        r_hat(s, a) = Q(s, a) - bootstrap_discount * stop_grad(V(s'))

    (V is the online value net, as in the reference; only the critic has a Polyak target). A candidate's score
    is the sum of r_hat over its transitions weighted by `component_discounts[name] ** t` (the feedback type's own
    segment discount, t counted from the candidate's first stored step, so a cum_estop prefix cancels and the
    suffix keeps its gamma ** stop_step factor). Each component contributes one top-one
    cross-entropy over its own K candidates (K and T may differ between components), averaged within the
    component; the critic loss is

        sum_i component_weights[i] * mean_choice_loss_i  +  reward_reg_coef * mean(r_hat ** 2)

    with the weights applied once, after the component means, and the regulariser pooled over every
    transition of the batch. One critic step per mixed batch.

    The value net (expectile regression onto the detached target critic) and the actor (advantage-weighted
    behavior cloning, weights min(exp((Q_target - V) / beta), clip_score)) train on the pooled transitions of
    every candidate of every component -- chosen and unchosen alike -- the same flatten-and-pool rule MixedPIQL
    uses, so a component's share of that pool is proportional to B_i * K_i * (T_i - 1), independent of its
    choice weight. There is no BC warm-up and no separate unlabeled replay (the reference's MetaWorld config
    also runs with an empty replay dataset; its D_o is the preference segments' own transitions).

    Transitions: a candidate of T stored steps has T - 1 in-window transitions. A component listed in
    `final_transition_components` instead uses all T steps and must carry `next_obs_last` (B, K, d) in its
    sub-batch (the successor of the last action); if it does not, training stops with an error naming the
    component and the field. An optional `terminal` field (B, K, T) zeroes the bootstrap at true terminals;
    MetaWorld has none (the 250-step limit is a timeout and bootstraps), so no dataset provides it today.
    Zero-padded components (a "horizon" field) are rejected, as in MixedPIQL.

    Args:
        tau, target_freq    : Polyak rate / period of the target critic
        expectile, beta     : IQL expectile; actor temperature (weights exp(adv / beta))
        clip_score          : cap on the actor weights
        reward_reg_coef     : coefficient of the implied-reward L2 regulariser (the reference's chi2_coeff)
        rl_discount         : discount of the RL problem (the V(s') bootstrap), distinct from the segment discounts
        target_clipping     : the reference's optional clamp of V(s') to +-1 / (reward_reg_coef * (1 - discount))
        component_weights   : Dict[str, float] choice-loss weight per component (default 1.0)
        component_discounts : Dict[str, float] segment discount per component (default 1.0 = flat sum)
        final_transition_components : component names that use the recorded final successor
    """

    def __init__(
        self,
        *args,
        tau: float = 0.005,
        target_freq: int = 1,
        expectile: float = 0.75,
        beta: float = 0.3333,
        clip_score: Optional[float] = 100.0,
        reward_reg_coef: float = 3.0,
        rl_discount: float = 0.99,
        target_clipping: bool = False,
        component_weights: Optional[Dict[str, float]] = None,
        component_discounts: Optional[Dict[str, float]] = None,
        final_transition_components: Optional[List[str]] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        assert isinstance(self.network, ActorCriticValuePolicy)
        assert 0.0 < expectile < 1.0 and beta > 0.0 and 0.0 < rl_discount < 1.0
        self.tau = tau
        self.target_freq = target_freq
        self.expectile = expectile
        self.beta = beta
        self.clip_score = clip_score
        self.reward_reg_coef = reward_reg_coef
        self.rl_discount = rl_discount
        self.target_clipping = target_clipping
        self.component_weights = {} if component_weights is None else dict(component_weights)
        self.component_discounts = {} if component_discounts is None else dict(component_discounts)
        for name, discount in self.component_discounts.items():
            assert 0.0 < discount <= 1.0, f"component '{name}': segment discount must be in (0, 1]"
        self.final_transition_components = set(final_transition_components or [])

    def setup_network(self, network_class: Type[torch.nn.Module], network_kwargs: Dict) -> None:
        self.network = network_class(
            self.processor.observation_space, self.processor.action_space, **network_kwargs
        ).to(self.device)
        self.target_network = network_class(
            self.processor.observation_space, self.processor.action_space, **network_kwargs
        ).to(self.device)
        self.target_network.load_state_dict(self.network.state_dict())
        for param in self.target_network.parameters():
            param.requires_grad = False

    def setup_optimizers(self) -> None:
        network_keys = ("actor", "critic", "value")
        default_kwargs = {k: v for k, v in self.optim_kwargs.items() if k not in network_keys}
        assert all([isinstance(self.optim_kwargs.get(k, dict()), dict) for k in network_keys])

        actor_kwargs = default_kwargs.copy()
        actor_kwargs.update(self.optim_kwargs.get("actor", dict()))
        self.optim["actor"] = self.optim_class(self.network.actor.parameters(), **actor_kwargs)

        # The encoder is trained with the critic, as in the reference (it is the identity for state observations).
        critic_kwargs = default_kwargs.copy()
        critic_kwargs.update(self.optim_kwargs.get("critic", dict()))
        critic_params = itertools.chain(self.network.critic.parameters(), self.network.encoder.parameters())
        self.optim["critic"] = self.optim_class(critic_params, **critic_kwargs)

        value_kwargs = default_kwargs.copy()
        value_kwargs.update(self.optim_kwargs.get("value", dict()))
        self.optim["value"] = self.optim_class(self.network.value.parameters(), **value_kwargs)

    # ------------------------------------------------------------------ batch -> transitions

    def _component_transitions(self, name: str, sub_batch: Dict) -> Dict[str, Any]:
        assert "horizon" not in sub_batch, f"component '{name}': zero-padded components are not supported."
        obs, action = sub_batch["obs"], sub_batch["action"]
        assert obs.dim() == 4 and action.dim() == 4, (
            f"component '{name}': expected 4D (B, K, T, obs_dim) / (B, K, T, act_dim), "
            f"got obs.shape={tuple(obs.shape)} action.shape={tuple(action.shape)}"
        )
        next_obs_last = None
        if name in self.final_transition_components:
            if "next_obs_last" not in sub_batch:
                raise ValueError(
                    f"component '{name}' is listed in final_transition_components but its dataset does not provide "
                    f"the successor of each candidate's last action (field 'next_obs_last' (B, K, obs_dim)); "
                    f"build it for this dataset or drop the component from final_transition_components."
                )
            next_obs_last = sub_batch["next_obs_last"]
            assert next_obs_last.shape == (obs.shape[0], obs.shape[1], obs.shape[3]), (
                f"component '{name}': next_obs_last must be (B, K, obs_dim), got {tuple(next_obs_last.shape)}"
            )
        tr = build_transitions(
            obs,
            action,
            rl_discount=self.rl_discount,
            segment_discount=self.component_discounts.get(name, 1.0),
            next_obs_last=next_obs_last,
            terminal=sub_batch.get("terminal"),
        )
        B, K, Tt = tr["obs"].shape[:3]
        return dict(
            obs=tr["obs"].flatten(0, 2),
            action=tr["action"].flatten(0, 2),
            next_obs=tr["next_obs"].flatten(0, 2),
            bootstrap=tr["bootstrap"].flatten(0, 2),
            time_weight=tr["time_weight"],
            B=B,
            K=K,
            Tt=Tt,
            label=sub_batch["label"].long(),
        )

    def _component_scores(self, comp: Dict[str, Any], r_hat: torch.Tensor) -> torch.Tensor:
        """r_hat: (E, B * K * Tt) implied rewards of this component's transitions -> (E, B, K) candidate scores."""
        E = r_hat.shape[0]
        return (r_hat.reshape(E, comp["B"], comp["K"], comp["Tt"]) * comp["time_weight"]).sum(dim=-1)

    # ------------------------------------------------------------------ training

    def train_step(self, batch: Dict[str, Dict], step: int, total_steps: int) -> Dict:
        assert isinstance(batch, dict), "MixedIPL requires a MixedFeedbackBuffer batch."
        comps = {name: self._component_transitions(name, sub_batch) for name, sub_batch in batch.items()}
        sizes = {name: c["obs"].shape[0] for name, c in comps.items()}
        obs = torch.cat([c["obs"] for c in comps.values()], dim=0)
        action = torch.cat([c["action"] for c in comps.values()], dim=0)
        next_obs = torch.cat([c["next_obs"] for c in comps.values()], dim=0)
        bootstrap = torch.cat([c["bootstrap"] for c in comps.values()], dim=0)

        z = self.network.encoder(obs)  # the critic's gradient reaches the encoder; the value net and actor see z.detach()
        z_detached = z.detach()
        with torch.no_grad():
            z_next = self.network.encoder(next_obs)

        # 1) Value: expectile regression onto the detached target critic (min over the critic ensemble).
        with torch.no_grad():
            target_q = torch.min(self.target_network.critic(z_detached, action), dim=0)[0]
        vs = self.network.value(z_detached)
        v_loss = iql_loss(vs, target_q.unsqueeze(0).expand_as(vs), self.expectile).mean()
        self.optim["value"].zero_grad(set_to_none=True)
        v_loss.backward()
        self.optim["value"].step()

        # 2) Critic: implied reward -> candidate scores -> choice cross-entropy per component, one shared step.
        qs = self.network.critic(z, action)  # (E, M)
        with torch.no_grad():
            next_v = torch.mean(self.network.value(z_next), dim=0, keepdim=True)  # no min trick on the value net
            if self.target_clipping:
                q_lim = 1.0 / (self.reward_reg_coef * (1.0 - bootstrap))
                next_v = torch.clamp(next_v, min=-q_lim, max=q_lim)
        r_hat = qs - bootstrap.unsqueeze(0) * next_v  # (E, M)

        choice_loss = 0.0
        logs: Dict[str, torch.Tensor] = {}
        start = 0
        for name, comp in comps.items():
            r_i = r_hat[:, start : start + sizes[name]]
            start += sizes[name]
            loss_i, accuracy_i = choice_cross_entropy(self._component_scores(comp, r_i), comp["label"])
            choice_loss = choice_loss + self.component_weights.get(name, 1.0) * loss_i
            logs[f"{name}_choice_loss"] = loss_i.detach()
            logs[f"{name}_choice_accuracy"] = accuracy_i
            logs[f"{name}_transitions"] = qs.new_tensor(float(sizes[name]))
        chi2_loss = self.reward_reg_coef * (r_hat**2).mean()
        critic_loss = choice_loss + chi2_loss
        self.optim["critic"].zero_grad(set_to_none=True)
        critic_loss.backward()
        self.optim["critic"].step()

        # 3) Actor: advantage-weighted behavior cloning with detached weights from the updated V.
        with torch.no_grad():
            adv = target_q - torch.mean(self.network.value(z_detached), dim=0)
            exp_adv = torch.exp(adv / self.beta)
            if self.clip_score is not None:
                exp_adv = torch.clamp(exp_adv, max=self.clip_score)
        dist = self.network.actor(z_detached)
        if isinstance(dist, torch.distributions.Distribution):
            log_prob = dist.log_prob(action)
            bc_loss = -(log_prob.sum(dim=-1) if log_prob.dim() == action.dim() else log_prob)
        elif torch.is_tensor(dist):
            assert dist.shape == action.shape
            bc_loss = F.mse_loss(dist, action, reduction="none").sum(dim=-1)
        else:
            raise ValueError("Invalid policy output provided")
        actor_loss = (exp_adv * bc_loss).mean()
        self.optim["actor"].zero_grad(set_to_none=True)
        actor_loss.backward()
        self.optim["actor"].step()

        # 4) Polyak update of the target critic (the only target network that is read).
        if step % self.target_freq == 0:
            with torch.no_grad():
                for param, target_param in zip(
                    self.network.critic.parameters(), self.target_network.critic.parameters()
                ):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        metrics = dict(
            loss=critic_loss.detach(),
            q_loss=choice_loss.detach() if torch.is_tensor(choice_loss) else qs.new_tensor(choice_loss),
            chi2_loss=chi2_loss.detach(),
            v_loss=v_loss.detach(),
            actor_loss=actor_loss.detach(),
            q=qs.detach().mean(),
            v=vs.detach().mean(),
            adv=adv.mean(),
            reward=r_hat.detach().mean(),
            reward_std=r_hat.detach().std(),
            transitions=qs.new_tensor(float(obs.shape[0])),
            **logs,
        )
        return self._to_floats(metrics)

    @staticmethod
    def _to_floats(metrics: Dict[str, torch.Tensor]) -> Dict[str, float]:
        keys = list(metrics.keys())
        values = torch.stack([metrics[k].reshape(()).float() for k in keys]).tolist()  # one device sync
        return dict(zip(keys, values))

    def validation_step(self, batch: Dict[str, Dict]) -> Dict:
        """Choice loss / accuracy of the current critic on held-out choice sets (optional validation dataset)."""
        with torch.no_grad():
            comps = {name: self._component_transitions(name, sub_batch) for name, sub_batch in batch.items()}
            obs = torch.cat([c["obs"] for c in comps.values()], dim=0)
            action = torch.cat([c["action"] for c in comps.values()], dim=0)
            next_obs = torch.cat([c["next_obs"] for c in comps.values()], dim=0)
            bootstrap = torch.cat([c["bootstrap"] for c in comps.values()], dim=0)
            z = self.network.encoder(obs)
            next_v = torch.mean(self.network.value(self.network.encoder(next_obs)), dim=0, keepdim=True)
            r_hat = self.network.critic(z, action) - bootstrap.unsqueeze(0) * next_v
            total = 0.0
            logs: Dict[str, torch.Tensor] = {}
            start = 0
            for name, comp in comps.items():
                n = comp["obs"].shape[0]
                loss_i, accuracy_i = choice_cross_entropy(
                    self._component_scores(comp, r_hat[:, start : start + n]), comp["label"]
                )
                start += n
                total = total + self.component_weights.get(name, 1.0) * loss_i
                logs[f"{name}_choice_loss"] = loss_i
                logs[f"{name}_choice_accuracy"] = accuracy_i
            logs["choice_loss"] = total if torch.is_tensor(total) else r_hat.new_tensor(total)
        return self._to_floats(logs)

    def _get_train_action(self, obs: Any, step: int, total_steps: int):
        batch = dict(obs=obs)
        with torch.no_grad():
            action = self.predict(batch, is_batched=False, sample=True)
        return action
