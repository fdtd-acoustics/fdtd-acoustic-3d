"""Collect training data for imitating greedy.

For every room the script stops at a few moments of an episode (0, 4, 8, 12 foams placed),
simulates the free slots and stores how much each one would lower the C50 deficit,
together with the observation the agent sees at that moment. Foams between the stops
are placed at random, so the data also covers states the greedy never reaches.

Every room is saved to its own file, so a stopped run loses nothing and
continues where it ended.

"""
import argparse
import functools
import time
from pathlib import Path

import numpy as np
import taichi as ti

import agent.foam_env as foam_env
from agent.foam_env import FoamEnv, c50_deficit, MAX_SLOTS, TRAIN_ROOM_SEEDS
from agent.train_ppo import MATERIAL_ID, FOAM_SIZE, MIC_COUNT, MAX_FREQ
from assets.rooms_2d.room_2d_generator import generate_room

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output" / "agent" / "greedy_data"
STOPS = (0, 4, 8, 12)   # number of foams placed when the slots are evaluated
SLOT_STRIDE = 2

def evaluate_slots(env: FoamEnv, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deficit drop and C50 per mic after adding one foam at each of `slots` to the current state."""
    placed = list(env.chosen_foams)
    drops = np.full(MAX_SLOTS, np.nan, dtype=np.float32)
    c50_after = np.full((MAX_SLOTS, env.mic_count), np.nan, dtype=np.float32)
    for slot in slots:
        env.chosen_foams = placed + [int(slot)]
        c50 = env._simulate_c50()
        drops[slot] = env.deficit - c50_deficit(c50)
        c50_after[slot] = c50
    env.chosen_foams = placed
    return drops, c50_after


def collect_room(env: FoamEnv, room_seed: int, rng: np.random.Generator) -> dict | None:
    """All stops of one room, or None when the room cannot be built or already meets the target."""
    try:
        env.reset(options={"room_seed": room_seed})
    except ValueError:
        return None
    if env.deficit == 0.0:
        return None

    records = {"obs": [], "mask": [], "drops": [], "c50_after": [], "c50_before": [],
               "deficit_before": [], "foams_placed": []}
    for stop_idx, stop in enumerate(STOPS):
        missing = stop - len(env.chosen_foams)
        if missing > 0:
            if stop >= env.foam_budget:
                break
            free = np.flatnonzero(env.action_masks())
            env.chosen_foams += [int(s) for s in rng.choice(free, size=missing, replace=False)]
            env.c50_per_mic = env._simulate_c50()
            env.deficit = c50_deficit(env.c50_per_mic)
            if env.deficit == 0.0:
                break  # nothing left to learn in this room

        mask = env.action_masks()
        free = np.flatnonzero(mask)
        # shift the start every stop, so over the stops every slot gets evaluated
        drops, c50_after = evaluate_slots(env, free[stop_idx % SLOT_STRIDE::SLOT_STRIDE])

        records["obs"].append(env._observation())
        records["mask"].append(mask)
        records["drops"].append(drops)
        records["c50_after"].append(c50_after)
        records["c50_before"].append(env.c50_per_mic.astype(np.float32))
        records["deficit_before"].append(env.deficit)
        records["foams_placed"].append(len(env.chosen_foams))

    data = {key: np.array(value) for key, value in records.items()}
    data["room_seed"] = room_seed
    data["slot_count"] = len(env.generated_room["foam_slots"])
    data["chosen_foams"] = np.array(env.chosen_foams)
    return data


def main():
    parser = argparse.ArgumentParser(description="Slot values on training rooms for imitating the greedy baseline")
    parser.add_argument("--rooms", type=int, default=90, help="Number of rooms to collect")
    parser.add_argument("--room-min", type=float, default=6.0, help="Smallest room side [m]")
    parser.add_argument("--room-max", type=float, default=12.0, help="Largest room side [m]")
    parser.add_argument("--shape", type=str, default="L-shape", help="Room shape, 'any' draws L, C, T or S")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the room order and the random foams")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    shape = None if args.shape == "any" else args.shape
    foam_env.generate_room = functools.partial(generate_room, shape_type=shape)

    args.out.mkdir(parents=True, exist_ok=True)
    ti.init(arch=ti.gpu, log_level=ti.ERROR)
    env = FoamEnv(material=MATERIAL_ID, foam_size=FOAM_SIZE, mic_count=MIC_COUNT, max_freq=MAX_FREQ,
                  room_size=(args.room_min, args.room_max))

    seeds = np.random.default_rng(args.seed).permutation(TRAIN_ROOM_SEEDS)
    done = len(list(args.out.glob("room_*.npz")))
    print(f"{done} rooms already in {args.out}")

    for room_seed in seeds:
        if done >= args.rooms:
            break
        path = args.out / f"room_{room_seed:05d}.npz"
        if path.exists():
            continue

        start = time.perf_counter()
        data = collect_room(env, int(room_seed), np.random.default_rng(int(room_seed)))
        if data is None:
            continue

        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.rename(path)
        done += 1
        stops = ", ".join(f"{n}: {d:.1f} dB" for n, d in zip(data["foams_placed"], data["deficit_before"]))
        print(f"[{done}/{args.rooms}] room {room_seed:5d} | {data['slot_count']} slots | "
              f"deficit at stops {stops} | {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
