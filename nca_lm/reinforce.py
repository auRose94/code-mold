"""RLVR: reinforcement from verifiable rewards — salt and food.

Rose's framing, operationalized: every sampled attempt is executed; correct
behavior is FOOD (+1.0), merely-running code is bland (-0.1), and errors are
SALT (-0.5). Advantages are reward minus a running EMA baseline, which keeps
a gradient alive in the all-salt cold start where per-group normalization
would produce zero; plain GRPO-style group normalization remains available.
The policy gradient pushes the field toward food and away from salt.

Loss = -mean(advantage * log P(sampled_tokens))
"""

import torch
import torch.nn.functional as F

from nca_lm.battery import score_correct
from agent import extract_code, run_code

REWARD_CORRECT = 1.0    # food
REWARD_RUNS = -0.1      # bland: nourishes nothing
REWARD_ERROR = -0.5     # salt: actively aversive, even when groups are uniform

# Running baseline (EMA): advantages r - baseline keep signal alive in
# all-salt cold-start groups, unlike per-group normalization.


def reward_for(code: str | None, task: str) -> tuple[float, str]:
    """Execute-and-verify. (reward, verdict)."""
    if code is None:
        return REWARD_ERROR, "salt: no code"
    runnable, _ = run_code(code)
    if not runnable:
        return REWARD_ERROR, "salt: crashes"
    ok, _ = score_correct(code, task)
    if ok:
        return REWARD_CORRECT, "food: behaves correctly"
    return REWARD_RUNS, "bland: runs, wrong behavior"


def group_advantages(rewards: torch.Tensor,
                     baseline: float | None = None) -> torch.Tensor:
    """Advantages: (r - baseline) when a running baseline is given
    (keeps signal in uniform groups), else GRPO-style group normalization."""
    if rewards.numel() == 0:
        return rewards
    if baseline is not None:
        return rewards - baseline
    mean = rewards.mean()
    std = rewards.std(unbiased=False)
    return (rewards - mean) / (std + 1e-6)


def policy_gradient_loss(logits: torch.Tensor, y: torch.Tensor,
                         advantages: torch.Tensor,
                         prompt_len: int) -> torch.Tensor:
    """REINFORCE loss over completion tokens only.

    ``logits``: (K, L, V) with grad; ``y``: (K, L) token targets;
    ``advantages``: (K,) scalar per sequence. Positions < prompt_len are
    masked (the prompt is context, not action).
    """
    K, L, _ = logits.shape
    logprobs = F.log_softmax(logits.float(), dim=-1)
    token_lp = logprobs.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    mask = torch.zeros(K, L, device=logits.device)
    mask[:, prompt_len:] = 1.0
    mask[y == -100] = 0.0  # padding: not part of the action space
    per_seq = (token_lp * mask).sum(dim=1)                       # (K,)
    return -(advantages.detach() * per_seq).mean()


def stated_confidence(p_right: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Each sample's mean ``right`` probability over its completion tokens:
    what the field said, as it answered, about its own answer. ``y`` is the
    step's target stream (``-100`` off the completion), and ``p_right[:, i]``
    is the cell's confidence in the token ``y[:, i]``."""
    said = (y != -100).to(p_right.dtype)
    return (p_right * said).sum(dim=1) / said.sum(dim=1).clamp(min=1)


def calibration_penalty(confidence: torch.Tensor,
                        correct: torch.Tensor) -> torch.Tensor:
    """Brier score of the stated confidence against the verifier's verdict:
    a confident wrong answer costs more than a diffident one, a diffident
    right answer more than a confident one, and a field that knows itself
    pays nothing."""
    return ((confidence - correct.to(confidence.dtype)) ** 2).mean()


@torch.no_grad()
def sample_group(model, tok, task: str, device: str, k: int,
                 max_new_tokens: int = 96, temperature: float = 0.9,
                 repetition_penalty: float = 1.2, seed: int | None = None,
                 prompt: str | None = None):
    """Sample k completions for one task. (input_ids, sampled_ids list)

    ``prompt`` overrides the default code scaffold: fact tasks answer in
    plain text and are prompted with their context alone.
    """
    from agent import build_prompt
    prompt = prompt if prompt is not None else build_prompt(task)
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids] * k, dtype=torch.long, device=device)
    outs = []
    for i in range(k):
        s = None if seed is None else seed + i
        out = model.generate(x[:1], max_new_tokens=max_new_tokens,
                             temperature=temperature, top_k=50,
                             repetition_penalty=repetition_penalty, seed=s)
        outs.append(out[0, len(ids):].tolist())
    return torch.tensor([ids] * k, dtype=torch.long), outs


def rlvr_step(model, tok, optimizer, tasks: list, device: str,
              k: int = 4, lr_scale: float = 1.0, max_new_tokens: int = 96,
              temperature: float = 0.9, seed: int | None = None,
              gen_budget: int = 24, baseline: float = 0.0,
              baseline_decay: float = 0.95,
              facts: list | None = None,
              calibration_weight: float = 0.0) -> dict:
    """One GRPO-style update over a batch of tasks. Returns telemetry.

    A task is either a code-task string or a truth.FactTask (conversation,
    verified against facts instead of a subprocess run); batches may mix
    both. ``facts`` backs the fact tasks, defaulting to the seed set.
    ``baseline`` is an EMA of past mean reward; the new baseline value is
    returned in the telemetry for the caller to thread through.

    ``calibration_weight`` (a model with decision heads, ``--arch
    field2d-attn-jev``): the verifier's verdict is also taught to the
    ``right`` head, as a Brier score on the confidence the field stated
    while answering. It is added to the loss even for a group the policy
    gradient has nothing to say about (every reward at the baseline).
    """
    from nca_lm.truth import FactTask, build_answer_prompt, load_facts, \
        reward_for_answer
    if facts is None and any(isinstance(t, FactTask) for t in tasks):
        facts = load_facts()
    calibrated = calibration_weight > 0 and hasattr(model, "forward_states")
    model.train()
    total_reward, food, salt = 0.0, 0, 0
    n_samples = 0
    all_losses = []
    new_baseline = baseline
    stated, off_by, judged = 0.0, 0.0, 0
    for t_i, task in enumerate(tasks[:gen_budget // k]):
        seed = None if seed is None else seed + t_i * 1000
        # A fact task is conversation: the context is its own prompt and
        # the verifier is the truth verdict, not a code run.
        fact_task = isinstance(task, FactTask)
        prompt_ids, sampled = sample_group(
            model, tok, task.context if fact_task else task, device, k,
            max_new_tokens, temperature, repetition_penalty=1.2, seed=seed,
            prompt=build_answer_prompt(task.context) if fact_task else None)
        texts = [tok.decode(s) for s in sampled]
        rewards, verdicts = [], []
        if fact_task:
            for text in texts:
                r, v = reward_for_answer(text, task.context, facts)
                rewards.append(r)
                verdicts.append(v)
        else:
            codes = [extract_code(t) for t in texts]
            for code, task_name in zip(codes, [task] * k):
                r, verdict = reward_for(code, task_name)
                rewards.append(r)
                verdicts.append(verdict)
        rewards_t = torch.tensor(rewards, device=device)
        adv = group_advantages(rewards_t, baseline=baseline)
        for r in rewards:
            new_baseline = baseline_decay * new_baseline + \
                (1 - baseline_decay) * r
        total_reward += float(rewards_t.sum())
        n_samples += len(rewards)
        food += sum(1 for v in verdicts if v.startswith("food"))
        salt += sum(1 for v in verdicts if v.startswith("salt"))
        no_gradient = adv.abs().sum() == 0  # baseline equals every reward
        if no_gradient and not calibrated:
            continue
        # Build (K, L) token stream: prompt + completion, with targets
        # shifted (predict token t from position t-1).
        L = max(len(prompt_ids[0]) + len(s) for s in sampled) + 1
        pad = int(prompt_ids[0, 0].item()) if prompt_ids.shape[1] else 0
        x = torch.full((k, L), pad, dtype=torch.long, device=device)
        y = torch.full((k, L), -100, dtype=torch.long, device=device)
        prompt_len = len(prompt_ids[0])
        for j, s in enumerate(sampled):
            seq = list(prompt_ids[0]) + list(s)
            seq = seq[:L]
            x[j, :len(seq)] = torch.tensor(seq, device=device)
            y[j, :len(seq) - 1] = torch.tensor(seq[1:], device=device)
        if calibrated:
            logits, states = model.forward_states(x)
        else:
            logits = model(x)
        loss = torch.zeros((), device=device)
        if not no_gradient:
            loss = loss + policy_gradient_loss(logits, y, adv, prompt_len) * lr_scale
        if calibrated:
            from nca_lm import jev
            p_right = model.decisions(states)["right"].softmax(-1)[..., jev.TRUE]
            confidence = stated_confidence(p_right, y)
            correct = rewards_t > 0
            loss = loss + calibration_weight * calibration_penalty(confidence, correct)
            stated += float(confidence.sum())
            off_by += float((confidence - correct.float()).abs().sum())
            judged += k
        loss.backward()
        all_losses.append(loss.item())
    calibration = {"confidence": stated / max(1, judged),
                   "miscalibration": off_by / max(1, judged)}
    if not all_losses:
        return {"loss": 0.0, "reward": total_reward / max(1, n_samples),
                "food": food, "salt": salt, "groups": 0,
                "baseline": new_baseline, **calibration}
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {"loss": sum(all_losses) / len(all_losses),
            "reward": total_reward / max(1, n_samples),
            "food": food, "salt": salt, "groups": len(all_losses),
            "baseline": new_baseline, **calibration}