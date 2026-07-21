"""
Full-weight FlowGRPO: SDE-reformulated flow-matching sampling + trajectory-level PPO loss,
reward from EditScore. The policy is the ENTIRE flow-matching trajectory, so gradient flows
through the full transformer forward and reaches every unfrozen LoRA weight.

ODE-to-SDE conversion (arXiv:2505.05470 "Flow-GRPO", Eq. 12), adapted to this repo's
`t: 1 (noise) -> 0 (data)`, `x_t = (1-t)*x_0 + t*x_1` convention. The deterministic ODE step
is replaced, at a random subset of steps, by a Gaussian transition kernel:

    sigma_t   = a * sqrt(t / (1 - t))                    # a = cfg.noise_scale, paper's a≈0.7
    drift     = v_theta(x_t, t) + sigma_t^2/(2t) * (x_t + (1-t)*v_theta(x_t, t))
    mean_next = x_t + drift * dt
    std       = sigma_t * sqrt(|dt|)                      # Euler-Maruyama: var scales with |dt|
    x_next    = mean_next + std * eps,   eps ~ N(0, I)

`sigma_t` is singular at t=0 and t=1, so step index 0 (t=1) is never selected as a stochastic
step and t is clamped away from both endpoints (see _sde_step). Log-prob of a transition is the
Gaussian log-likelihood of the realized x_next under N(mean_next, std^2), averaged (not summed)
over non-batch dims, since only the DIFFERENCE between old/new log-probs feeds the PPO ratio
(the -0.5*log(2*pi*std^2) constant cancels exactly: same t, dt, sigma_t on both sides, only
mean_next depends on the trainable weights).

Cost note: computing the NEW policy's log-prob requires re-running the full transformer forward
(with grad) once per sampled step, batched over all G rollouts. compute_full_grpo_loss backward()s
each step immediately and discards its graph before the next (see its docstring), so peak memory
no longer scales with the number of stochastic steps -- but each step's forward still runs twice
(once no_grad, once with grad), and the with-grad passes are still one extra full forward+backward
each. Tune num_rollouts / num_sampling_steps / stochastic_step_ratio down first if this is still
too slow or blows VRAM.

KL regularization (cfg.kl_coeff > 0): the policy is a LoRA/MoE-LoRA adapter on top of a frozen
pretrained transformer, so the natural reference policy is the base model with adapters disabled
(`transformer.disable_adapters()`) -- no second model copy needed. Because the transition kernel's
std (sigma_t*sqrt(|dt|), see _sde_step) depends only on t/dt/noise_scale and not on the velocity
prediction, policy and reference share the same std at a given step, so
KL(N(mean_new,std^2) || N(mean_ref,std^2)) reduces to the closed form
(mean_new - mean_ref)^2 / (2*std^2) -- exact, no log-ratio sampling estimator needed. This costs one
extra no_grad transformer forward (adapters disabled) per captured step.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from flux.pipeline_tools import decode_latents, encode_images_kontext, prepare_text_input
from .editscore_reward import EditScoreReward, tensor_to_pil


@dataclass
class FullGRPOConfig:
    num_rollouts: int = 4            # G
    num_sampling_steps: int = 12     # T (rollout-only; independent of the supervised path)
    stochastic_step_ratio: float = 0.3
    noise_scale: float = 0.7         # a in sigma_t = a*sqrt(t/(1-t)); paper's ablation optimum
    clip_eps: float = 0.2
    rl_coeff: float = 1.0
    supervised_coeff: float = 1.0
    kl_coeff: float = 0.0             # weight on KL(policy || frozen base model); 0 disables it


def _repeat_conditioning(
    prompt_embeds: torch.Tensor,
    pooled_prompt_embeds: torch.Tensor,
    x_cond: torch.Tensor,
    G: int,
    B: int,
    device: torch.device,
    guidance_embeds: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Repeat one batch's conditioning G times along the batch axis (block g occupies rows
    [g*B:(g+1)*B]) -- shared by the no-grad rollout and the grad-enabled log-prob recompute so
    both use identical conditioning."""
    prompt_embeds_g = prompt_embeds.repeat(G, 1, 1)
    pooled_g = pooled_prompt_embeds.repeat(G, 1)
    x_cond_g = x_cond.repeat(G, 1, 1)
    guidance = (
        torch.ones(G * B, device=device, dtype=torch.float32) if guidance_embeds else None
    )
    return prompt_embeds_g, pooled_g, x_cond_g, guidance


def _sde_step(
    x_t: torch.Tensor,
    v: torch.Tensor,
    t_scalar: torch.Tensor,
    dt: torch.Tensor,
    noise_scale: float,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Euler-Maruyama discretization of one SDE step (see module docstring). Returns
    (mean_next, std) of the Gaussian transition kernel p(x_{t+dt} | x_t) -- sampling/log-prob
    happens at the call site so the same kernel serves both the no-grad rollout and the
    grad-enabled recompute of a captured (x_t, x_next) pair.

    t is clamped into [eps, 1-eps]; callers must never invoke this at the true t=1 boundary
    (excluded from the stochastic step pool in _sample_rollouts_full).
    """
    t_safe = t_scalar.clamp(eps, 1.0 - eps)
    sigma_t = noise_scale * torch.sqrt(t_safe / (1.0 - t_safe))
    drift = v + (sigma_t ** 2 / (2.0 * t_safe)) * (x_t + (1.0 - t_safe) * v)
    mean_next = x_t + drift * dt
    std = sigma_t * torch.sqrt(dt.abs())
    return mean_next, std


def _gaussian_transition_log_prob(
    x_next: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    """log N(x_next; mean, std^2), computed in float32 for numerical stability regardless of the
    latents' training dtype, averaged (not summed) over non-batch dims -- see module docstring
    for why mean-vs-sum doesn't affect the PPO ratio. Returns a [B] tensor."""
    x_next32 = x_next.float()
    mean32 = mean.float()
    std32 = std.float().clamp_min(1e-8)
    log_prob = -0.5 * (x_next32 - mean32) ** 2 / (std32 ** 2) - torch.log(std32) - 0.5 * math.log(2 * math.pi)
    dims = list(range(1, log_prob.ndim))
    return log_prob.mean(dim=dims)


@torch.no_grad()
def _sample_rollouts_full(
    pl_module,
    prompt_embeds: torch.Tensor,
    pooled_prompt_embeds: torch.Tensor,
    text_ids: torch.Tensor,
    x_cond: torch.Tensor,
    img_ids: torch.Tensor,
    x0_shape: torch.Size,
    G: int,
    T: int,
    stochastic_step_ratio: float,
    noise_scale: float,
    concat_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[int, dict]]:
    """
    Batched G rollouts under the SDE-reformulated sampler -- the trajectory ITSELF is
    stochastic at the sampled steps; the injected noise IS the RL-trainable action here.

    Returns:
        final_latents: [G*B, N, C] predicted x_0 (data) latent tokens
        old_logprob:   [G*B] transition log-prob at sampling time (no grad; PPO reference),
                        averaged over the stochastic steps that were sampled
        step_captures: {step_idx: {"x_before": cpu Tensor, "x_next": cpu Tensor, "t": float,
                        "dt": float}} needed to recompute the new-policy log-prob later, WITH
                        grad, by re-running the transformer forward on x_before.
    """
    B = x_cond.shape[0]
    device, dtype = x_cond.device, x_cond.dtype

    prompt_embeds_g, pooled_g, x_cond_g, guidance = _repeat_conditioning(
        prompt_embeds, pooled_prompt_embeds, x_cond, G, B, device,
        pl_module.transformer.config.guidance_embeds,
    )

    x1_single = torch.randn(x0_shape, device=device, dtype=dtype)
    x_t = x1_single.repeat(G, 1, 1)

    t_schedule = torch.linspace(1.0, 0.0, T + 1, device=device)
    assert T >= 2, f"full GRPO needs num_sampling_steps >= 2 to keep t=1 deterministic, got {T}"
    num_stochastic = min(max(1, round(T * stochastic_step_ratio)), T - 1)
    # Step index 0 (t=1) is excluded from the pool: sigma_t = noise_scale*sqrt(t/(1-t)) is
    # singular there (see _sde_step).
    stochastic_steps = set(random.sample(range(1, T), num_stochastic))

    step_captures: Dict[int, dict] = {}
    logprob_terms: List[torch.Tensor] = []

    was_training = pl_module.transformer.training
    pl_module.transformer.eval()
    try:
        for i in range(T):
            t_cur = t_schedule[i].repeat(G * B)
            v = pl_module.transformer(
                hidden_states=torch.cat((x_t, x_cond_g), dim=concat_dim),
                timestep=t_cur,
                guidance=guidance,
                pooled_projections=pooled_g,
                encoder_hidden_states=prompt_embeds_g,
                txt_ids=text_ids,
                img_ids=img_ids,
                joint_attention_kwargs=None,
                return_dict=False,
            )[0]
            if pl_module.use_sequence_conditioning:
                v = v[:, : x_t.shape[1]]

            dt = t_schedule[i + 1] - t_schedule[i]
            if i in stochastic_steps:
                mean_next, std = _sde_step(x_t, v, t_schedule[i], dt, noise_scale)
                x_next = mean_next + std * torch.randn_like(x_t)
                logprob_terms.append(_gaussian_transition_log_prob(x_next, mean_next, std))
                step_captures[i] = {
                    "x_before": x_t.detach().cpu(),
                    "x_next": x_next.detach().cpu(),
                    "t": t_schedule[i].item(),
                    "dt": dt.item(),
                }
                x_t = x_next
            else:
                x_t = x_t + v * dt
    finally:
        if was_training:
            pl_module.transformer.train()

    old_logprob = (
        torch.stack(logprob_terms, dim=0).mean(dim=0)
        if logprob_terms
        else torch.zeros(G * B, device=device)
    )
    return x_t, old_logprob, step_captures


def compute_full_grpo_loss(
    pl_module,
    batch: dict,
    reward_model: EditScoreReward,
    cfg: FullGRPOConfig,
    backward_fn,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Full-weight FlowGRPO loss for one training step: sample G rollouts per input under the
    SDE-reformulated sampler, score the decoded images with EditScore, PPO-clip the trajectory
    policy against the group-normalized advantage. Does NOT include the supervised flow-matching
    loss -- callers combine that with `pl_module.step(batch)` themselves (see model.py's
    rl_step). Gradient flows through the FULL transformer forward at each sampled step, so it
    reaches every unfrozen LoRA weight.

    Memory: recomputing the new policy's log-prob at each captured step, with grad, allocates a
    full transformer activation graph (further multiplied by gradient checkpointing's saved
    block-boundary tensors). Summing every step's graph before a single backward() -- the naive
    approach -- keeps ALL captured steps' graphs alive simultaneously, so peak memory scales with
    the number of stochastic steps on top of the G*B rollout batch; this is what was blowing out
    VRAM (all captured steps had to coexist in memory until one final backward). Instead, this
    recomputes each step TWICE:
      1. no_grad, to get the real new_logprob values -- needed to compute the exact,
         correctly-clipped PPO gradient coefficient d(loss)/d(new_logprob) via a small
         transformer-free autograd leaf (so we don't have to hand-derive the clip's subgradient).
      2. with grad, immediately calling `backward_fn` (pl_module.manual_backward, see model.py)
         after each step and letting its graph go out of scope before the next step runs -- so
         only one step's activations are ever resident at a time.
    This trades one extra no_grad forward pass per captured step for a memory footprint that no
    longer scales with the number of stochastic steps. Returns a detached scalar (for logging
    only -- gradients have already been applied via backward_fn by the time this returns).
    """
    if not pl_module.use_sequence_conditioning:
        raise NotImplementedError("Full-GRPO rollout currently only supports Kontext sequence conditioning")

    imgs = batch["image"]
    cond_imgs = batch["condition"]
    prompts = batch["description"]
    B = imgs.shape[0]
    G = cfg.num_rollouts
    assert G >= 2, f"full GRPO needs at least 2 rollouts per group to normalize advantages, got num_rollouts={G}"

    with torch.no_grad():
        prompt_embeds, pooled_prompt_embeds, text_ids = prepare_text_input(
            pl_module.flux_kontext_pipe, prompts
        )
        x_0, x_cond, img_ids = encode_images_kontext(
            pl_module.flux_kontext_pipe, imgs, cond_imgs, prompt_embeds.dtype, pl_module.device
        )

    final_latents, old_logprob, step_captures = _sample_rollouts_full(
        pl_module,
        prompt_embeds,
        pooled_prompt_embeds,
        text_ids,
        x_cond,
        img_ids,
        x_0.shape,
        G,
        cfg.num_sampling_steps,
        cfg.stochastic_step_ratio,
        cfg.noise_scale,
        concat_dim=1,
    )

    if not step_captures:
        # No stochastic step got sampled at all (degenerate stochastic_step_ratio /
        # num_sampling_steps combo) -- nothing to score a policy gradient against.
        zero = torch.zeros((), device=pl_module.device)
        return zero, {
            "reward_mean": 0.0, "reward_std": 0.0, "rl_loss": 0.0,
            "kl_mean": 0.0, "kl_loss": 0.0, "ratio_mean": 1.0,
            "sde_steps": "",
        }

    height, width = imgs.shape[-2:]
    with torch.no_grad():
        pil_images = decode_latents(pl_module.flux_kontext_pipe, final_latents, height, width)
    cond_pils = [tensor_to_pil(c) for c in cond_imgs] * G
    prompts_g = list(prompts) * G
    rewards = reward_model.score_batch(cond_pils, pil_images, prompts_g).to(pl_module.device)

    # Group = the same original sample's G rollouts (identical initial noise, see
    # _sample_rollouts_full) -> per-sample advantage normalization across the G axis.
    rewards_g = rewards.view(G, B)
    advantages = (rewards_g - rewards_g.mean(dim=0, keepdim=True)) / (
        rewards_g.std(dim=0, keepdim=True) + 1e-8
    )
    advantages = advantages.reshape(G * B).detach()
    prompt_embeds_g, pooled_g, x_cond_g, guidance = _repeat_conditioning(
        prompt_embeds, pooled_prompt_embeds, x_cond, G, B, pl_module.device,
        pl_module.transformer.config.guidance_embeds,
    )

    def _recompute_step(captured: dict, grad_enabled: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rerun the transformer forward on the captured (x_before, x_next) pair under the
        current (adapter-enabled) policy. Returns (logprob, mean_next, std) -- mean_next/std are
        also the KL term's policy-side inputs, so callers get both without a second forward."""
        x_before = captured["x_before"].to(pl_module.device)
        x_next = captured["x_next"].to(pl_module.device)
        t_scalar = torch.tensor(captured["t"], device=pl_module.device)
        dt = torch.tensor(captured["dt"], device=pl_module.device)
        t_batched = t_scalar.repeat(x_before.shape[0])

        with torch.set_grad_enabled(grad_enabled):
            v_new = pl_module.transformer(
                hidden_states=torch.cat((x_before, x_cond_g), dim=1),
                timestep=t_batched,
                guidance=guidance,
                pooled_projections=pooled_g,
                encoder_hidden_states=prompt_embeds_g,
                txt_ids=text_ids,
                img_ids=img_ids,
                joint_attention_kwargs=None,
                return_dict=False,
            )[0]
            if pl_module.use_sequence_conditioning:
                v_new = v_new[:, : x_before.shape[1]]
            mean_next, std = _sde_step(x_before, v_new, t_scalar, dt, cfg.noise_scale)
            logprob = _gaussian_transition_log_prob(x_next, mean_next, std)
        return logprob, mean_next, std

    def _reference_step_mean(captured: dict) -> torch.Tensor:
        """Reference transition mean under the frozen base pretrained model (adapters disabled),
        no grad -- the KL anchor. std is identical to the policy's at this step (see _sde_step:
        it depends only on t/dt/noise_scale, not v), so only mean_ref is needed here."""
        x_before = captured["x_before"].to(pl_module.device)
        t_scalar = torch.tensor(captured["t"], device=pl_module.device)
        dt = torch.tensor(captured["dt"], device=pl_module.device)
        t_batched = t_scalar.repeat(x_before.shape[0])

        with torch.no_grad():
            pl_module.transformer.disable_adapters()
            try:
                v_ref = pl_module.transformer(
                    hidden_states=torch.cat((x_before, x_cond_g), dim=1),
                    timestep=t_batched,
                    guidance=guidance,
                    pooled_projections=pooled_g,
                    encoder_hidden_states=prompt_embeds_g,
                    txt_ids=text_ids,
                    img_ids=img_ids,
                    joint_attention_kwargs=None,
                    return_dict=False,
                )[0]
            finally:
                pl_module.transformer.enable_adapters()
            if pl_module.use_sequence_conditioning:
                v_ref = v_ref[:, : x_before.shape[1]]
            mean_ref, _ = _sde_step(x_before, v_ref, t_scalar, dt, cfg.noise_scale)
        return mean_ref

    def _kl_per_step(mean_new: torch.Tensor, mean_ref: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """Closed-form KL(N(mean_new,std^2) || N(mean_ref,std^2)) = (mean_new-mean_ref)^2/(2*std^2),
        averaged over non-batch dims to match _gaussian_transition_log_prob's convention. [B]."""
        kl = (mean_new.float() - mean_ref.float()) ** 2 / (2 * std.float().clamp_min(1e-8) ** 2)
        return kl.mean(dim=list(range(1, kl.ndim)))

    use_kl = cfg.kl_coeff != 0.0
    num_steps = len(step_captures)

    # ---- Pass 1 (no grad): real new_logprob values -> exact PPO gradient coefficient; also
    # caches mean_ref per step (one no_grad reference forward each) so Pass 2 doesn't redo it ----
    mean_ref_cache: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        new_logprob_terms = []
        kl_terms = []
        for step_idx, c in step_captures.items():
            logprob, mean_new, std = _recompute_step(c, grad_enabled=False)
            new_logprob_terms.append(logprob)
            if use_kl:
                mean_ref = _reference_step_mean(c)
                mean_ref_cache[step_idx] = mean_ref
                kl_terms.append(_kl_per_step(mean_new, mean_ref, std))
        new_logprob_value = torch.stack(new_logprob_terms, dim=0).mean(dim=0)
        kl_mean_value = (
            torch.stack(kl_terms, dim=0).mean() if kl_terms else torch.zeros((), device=pl_module.device)
        )

    # Shallow, transformer-free graph: exp/clamp/min only, so autograd gives the exact PPO
    # clip subgradient at this ratio for free instead of hand-deriving the piecewise cases.
    new_logprob_leaf = new_logprob_value.clone().requires_grad_(True)
    ratio = torch.exp(new_logprob_leaf - old_logprob)
    clipped = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps)
    rl_loss = -torch.min(ratio * advantages, clipped * advantages).mean()
    (cfg.rl_coeff * rl_loss).backward()
    # mean over steps in the real new_logprob -> distribute the coefficient evenly per step.
    step_coeff = (new_logprob_leaf.grad / num_steps).detach()

    # ---- Pass 2 (with grad): backward per step immediately, freeing each graph before the next.
    # The KL term is added directly (no clip, so no leaf trick needed) -- mean_ref is reused
    # from Pass 1's no_grad cache since the reference model's weights are frozen. ----
    for step_idx, captured in step_captures.items():
        logprob, mean_next, std = _recompute_step(captured, grad_enabled=True)
        step_loss = (logprob * step_coeff).sum()
        if use_kl:
            kl_step = _kl_per_step(mean_next, mean_ref_cache[step_idx], std)
            step_loss = step_loss + cfg.kl_coeff * (kl_step.mean() / num_steps)
        backward_fn(step_loss)

    stats = {
        "reward_mean": rewards.mean().item(),
        "reward_std": rewards.std().item(),
        "rl_loss": rl_loss.item(),
        "kl_mean": kl_mean_value.item(),
        "kl_loss": (cfg.kl_coeff * kl_mean_value).item(),
        "ratio_mean": ratio.mean().item(),
        # comma-separated (not a list) so every wandb.log call reports the same value type
        # regardless of how many stochastic steps got sampled that iteration.
        "sde_steps": ", ".join(str(i) for i in sorted(step_captures.keys())),
    }
    return (cfg.rl_coeff * rl_loss).detach(), stats
