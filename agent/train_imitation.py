"""Teach the policy to imitate the greedy baseline, using the data of collect_greedy_data.py.

For every stored state the target is a soft ranking of the evaluated slots: softmax(drop / TEMPERATURE),
so slots almost as good as the best one also get probability. Slots that were not evaluated
are left out of the loss. Only the actor is trained here, the critic learns later in PPO.

Rooms (not states) are split into training and validation, so validation shows how the policy
does in rooms it has never seen.

The result is a normal MaskablePPO model, PPO continues from it
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from agent.collect_greedy_data import OUTPUT_DIR as DATA_DIR
from agent.foam_env import FoamEnv
from agent.slot_policy import SlotPolicy
from agent.train_ppo import MATERIAL_ID, FOAM_SIZE, MIC_COUNT, MAX_FREQ, OUTPUT_ROOT

TEMPERATURE = 0.2    # [dB] slots this much worse than the best get e^-1 of its probability
VAL_FRACTION = 0.2   # fraction of rooms kept for validation
TOP_FRACTION = 0.1   # "hit" = the chosen slot is among the best 10% of the evaluated ones


def load_rooms(paths: list[Path]) -> tuple[torch.Tensor, torch.Tensor]:
    """Observations and slot values (NaN = not evaluated) of all stops of the given rooms."""
    obs, drops = [], []
    for path in paths:
        data = np.load(path)
        obs.append(data["obs"])
        drops.append(data["drops"])
    return torch.as_tensor(np.concatenate(obs)), torch.as_tensor(np.concatenate(drops))


def slot_logits(model: MaskablePPO, obs: torch.Tensor) -> torch.Tensor:
    """Raw slot scores of the actor"""
    policy = model.policy
    return policy.action_net(policy.mlp_extractor.forward_actor(policy.extract_features(obs)))


def imitation_loss(logits: torch.Tensor, drops: torch.Tensor) -> torch.Tensor:
    """Cross-entropy between the policy and the soft greedy ranking (over the evaluated slots only)"""
    evaluated = ~torch.isnan(drops)
    # Calculate target probabilities
    target = torch.softmax(torch.where(evaluated, drops, -torch.inf) / TEMPERATURE, dim=1)

    # Calculate policy log-probabilities
    log_probs = torch.log_softmax(logits.masked_fill(~evaluated, -torch.inf), dim=1)

    # Calculate cross-entropy over evaluated slots
    return -(target * log_probs.masked_fill(~evaluated, 0.0)).sum(dim=1).mean()


@torch.no_grad()
def choice_quality(logits: torch.Tensor, drops: torch.Tensor) -> dict:
    """How good the favourite slot of the policy is, compared with the best one and with a random one."""
    evaluated = ~torch.isnan(drops)
    values = torch.where(evaluated, drops, -torch.inf)
    best = values.max(dim=1).values
    chosen = values.gather(1, logits.masked_fill(~evaluated, -torch.inf).argmax(dim=1, keepdim=True)).squeeze(1)
    threshold = torch.nanquantile(drops, 1.0 - TOP_FRACTION, dim=1)
    return {
        "lost_db": float((best - chosen).mean()),              # deficit drop missed vs the greedy choice
        "random_lost_db": float((best - drops.nanmean(dim=1)).mean()),
        "hit": float((chosen >= threshold).float().mean()),    # random choice gives ~TOP_FRACTION
    }


def main():
    parser = argparse.ArgumentParser(description="Pre-train the policy by imitating the greedy baseline")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run", type=str, default="imitation", help="Output goes to output/agent/<run>")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    paths = sorted(args.data.glob("room_*.npz"))
    paths = [paths[i] for i in rng.permutation(len(paths))]
    val_count = max(1, int(len(paths) * VAL_FRACTION))
    train_obs, train_drops = load_rooms(paths[val_count:])
    val_obs, val_drops = load_rooms(paths[:val_count])
    print(f"{len(paths) - val_count} training rooms ({len(train_obs)} states), "
          f"{val_count} validation rooms ({len(val_obs)} states)")

    env = FoamEnv(material=MATERIAL_ID, foam_size=FOAM_SIZE, mic_count=MIC_COUNT, max_freq=MAX_FREQ)
    model = MaskablePPO(SlotPolicy, env, n_steps=256, batch_size=64, n_epochs=10, gamma=1.0,
                        learning_rate=args.lr, seed=args.seed, device="cpu")
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=args.lr)

    output_dir = OUTPUT_ROOT / args.run
    output_dir.mkdir(parents=True, exist_ok=True)
    best_lost = np.inf
    for epoch in range(1, args.epochs + 1):
        model.policy.train()
        order = torch.randperm(len(train_obs))
        for start in range(0, len(order), args.batch):
            batch = order[start:start + args.batch]
            loss = imitation_loss(slot_logits(model, train_obs[batch]), train_drops[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.policy.eval()
        with torch.no_grad():
            train_logits, val_logits = slot_logits(model, train_obs), slot_logits(model, val_obs)
        train_q, val_q = choice_quality(train_logits, train_drops), choice_quality(val_logits, val_drops)
        # the policy that loses least on unseen rooms is kept, later epochs may only memorise the training rooms
        improved = val_q["lost_db"] < best_lost
        if improved:
            best_lost = val_q["lost_db"]
            model.save(output_dir / "ppo_imitation")
        if improved or epoch % 10 == 0:
            print(f"epoch {epoch:3d} | loss train {float(imitation_loss(train_logits, train_drops)):.3f} "
                  f"val {float(imitation_loss(val_logits, val_drops)):.3f} | "
                  f"lost vs best [dB] train {train_q['lost_db']:.2f} val {val_q['lost_db']:.2f} "
                  f"(random {val_q['random_lost_db']:.2f}) | top {TOP_FRACTION:.0%} hit "
                  f"train {train_q['hit']:.0%} val {val_q['hit']:.0%}" + ("  * saved" if improved else ""))

    print(f"Saved model: {output_dir / 'ppo_imitation'}.zip (validation loss vs best {best_lost:.2f} dB)")


if __name__ == "__main__":
    main()
