#Note:- This script was ran on google colab so it might not work on local.
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

CAR_FILE = "car_features.csv"
ROAD_FILE = "road_features.csv"
OUTPUT_FILE = "car_road_pairs.csv"
CHECKPOINT_FILE = "qwen_choice_checkpoint.csv"
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

USE_4BIT = True
N_PAIRS = 5000
CHECKPOINT_INTERVAL = 25
MAX_CONSECUTIVE_ERRORS = 20
PRINT_RAW_FIRST = 5
SEED = 42
ADD_CLEAN_ROAD = True

LABELS = ["Good", "Better", "Best"]
N_OPTIONS = len(LABELS)

CAR_COLS = ["Brand", "Model", "Fuel_Type", "Transmission", "Engine_CC", "Seating_Capacity"]
POT, SB, UN = "pithole_count", "speedbreakers_count", "unpaved_count"

SYSTEM_PROMPT = (
    "You are an automotive and Indian road-safety engineer evaluating vehicle-road suitability. "
    "Evaluate how well a given vehicle handles the specified Indian road hazards based on real-world "
    "ground clearance, suspension durability, engine torque/displacement, and drivetrain:\n"
    "- Best: High ground-clearance SUV/MUV (e.g., Bolero, Scorpio, XUV300, XUV700, Harrier, Creta, "
    "Urban Cruiser, Innova, Fortuner) with adequate engine capacity (>=1200cc) on rough/unpaved/potholed roads, "
    "OR any well-balanced vehicle on a smooth hazard-free road.\n"
    "- Better: Mid-suitability match — e.g., an SUV/MUV with smaller engine on moderate hazards, "
    "a sedan/hatchback (e.g., Swift, Baleno, Dzire, Verna, Vento, City) on light-to-moderate hazards (1-2 total hazards), "
    "or a high-clearance vehicle with minor spec limitations on rough roads.\n"
    "- Good: Baseline/low suitability — e.g., low ground-clearance hatchback or sedan on heavily damaged roads "
    "(>=3 potholes/unpaved patches or high speed breakers), or underpowered (<1000cc) vehicles on rough terrain.\n\n"
    "Respond with ONLY one word: Good, Better, or Best."
)


def load_data():
    cars = pd.read_csv(CAR_FILE)
    roads = pd.read_csv(ROAD_FILE)
    for c in CAR_COLS:
        if c not in cars.columns:
            raise SystemExit(f"Car column '{c}' not found. Columns: {list(cars.columns)}")
    for c in (POT, SB, UN):
        if c not in roads.columns:
            raise SystemExit(f"Road column '{c}' not found. Columns: {list(roads.columns)}")

    car_cfg = cars[CAR_COLS].drop_duplicates().reset_index(drop=True)
    road_cfg = roads[[POT, SB, UN]].drop_duplicates()
    if ADD_CLEAN_ROAD:
        road_cfg = pd.concat([road_cfg, pd.DataFrame([{POT: 0, SB: 0, UN: 0}])]).drop_duplicates()
    road_cfg = road_cfg.reset_index(drop=True)
    road_cfg["bin"] = (road_cfg[POT] + road_cfg[SB] + road_cfg[UN]).clip(upper=4)

    print(
        f"Cars: {len(cars)} rows -> {len(car_cfg)} unique configurations "
        f"({car_cfg[['Brand', 'Model']].drop_duplicates().shape[0]} models)"
    )
    print(f"Roads: {len(roads)} images -> {len(road_cfg)} unique (pothole, speed-breaker, unpaved) triples")
    print(f"Maximum possible unique pairs: {len(car_cfg) * len(road_cfg)}")
    return car_cfg, road_cfg


def make_pairs(car_cfg, road_cfg, n_pairs):
    rng = np.random.default_rng(SEED)
    max_pairs = len(car_cfg) * len(road_cfg)
    if n_pairs > max_pairs:
        print(f"Only {max_pairs} unique pairs exist; using all of them.")
        n_pairs = max_pairs

    bins = {b: g.index.to_numpy() for b, g in road_cfg.groupby("bin")}
    bin_ids = sorted(bins)
    seen, pairs = set(), []
    while len(pairs) < n_pairs:
        b = bin_ids[rng.integers(len(bin_ids))]
        r = int(rng.choice(bins[b]))
        c = int(rng.integers(len(car_cfg)))
        if (c, r) in seen:
            continue
        seen.add((c, r))
        pairs.append((c, r))
    return pairs


def _plural(n, word, plural=None):
    n = int(n)
    return f"{n} {word}" if n == 1 else f"{n} {plural or word + 's'}"


def build_user_prompt(car, road):
    total_hazards = int(road[POT] + road[SB] + road[UN])
    condition = "smooth hazard-free road" if total_hazards == 0 else f"road with {total_hazards} total hazards"
    return (
        f"Vehicle: {car['Brand']} {car['Model']}, {car['Fuel_Type']}, "
        f"{car['Transmission']} transmission, {car['Engine_CC']} cc engine, "
        f"{car['Seating_Capacity']} seats.\n"
        f"Road condition: {condition} — "
        f"{_plural(road[POT], 'pothole')}, {_plural(road[SB], 'speed breaker')}, and "
        f"{_plural(road[UN], 'unpaved (dirt or gravel) patch', 'unpaved (dirt or gravel) patches')}.\n"
        f"Suitability rating (Good, Better, or Best):"
    )


def initialize_model():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    kwargs = {"device_map": "auto"}
    if USE_4BIT:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    print(f"Loading {MODEL_NAME}...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **kwargs)
    model.eval()

    label_token_ids = []
    for lbl in LABELS:
        ids = tok.encode(lbl, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Label '{lbl}' tokenized into multiple tokens: {ids}")
        label_token_ids.append(ids[0])

    label_token_tensor = torch.tensor(label_token_ids, device=model.device)

    def judge(user_prompt):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tok(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, label_token_tensor].float()
            probs = torch.softmax(logits, dim=0).cpu().tolist()
        return probs

    print("Model ready.")
    return judge


def get_label(judge, user_prompt):
    probs = np.asarray(judge(user_prompt), dtype=float)
    if probs.shape != (N_OPTIONS,) or not np.isfinite(probs).all():
        raise ValueError(f"Bad probability vector: {probs}")
    probs = probs / probs.sum()
    best_idx = int(np.argmax(probs))
    label = LABELS[best_idx]
    confidence = float(probs[best_idx])
    norm_confidence = float((N_OPTIONS * confidence - 1.0) / (N_OPTIONS - 1.0))
    return label, confidence, norm_confidence, probs


def load_checkpoint():
    if Path(CHECKPOINT_FILE).exists():
        ck = pd.read_csv(CHECKPOINT_FILE)
        print(f"Resuming: {len(ck)} pairs already labelled.")
        return ck.to_dict("records")
    return []


def generate_labels(judge, car_cfg, road_cfg, pairs):
    records = load_checkpoint()
    done = {(int(r["car_i"]), int(r["road_i"])) for r in records}
    todo = [p for p in pairs if p not in done]
    print(f"Pairs requested: {len(pairs)} | already done: {len(pairs) - len(todo)} | to do: {len(todo)}")

    errors, consecutive, printed, t0, n_new = 0, 0, 0, time.time(), 0
    for c_i, r_i in tqdm(todo):
        user_prompt = build_user_prompt(car_cfg.iloc[c_i], road_cfg.iloc[r_i])
        try:
            label, confidence, norm_conf, probs = get_label(judge, user_prompt)
        except Exception as e:
            errors += 1
            consecutive += 1
            print(f"\nError on pair ({c_i}, {r_i}): {e}")
            if consecutive >= MAX_CONSECUTIVE_ERRORS:
                print("Too many consecutive errors; stopping. Progress is saved.")
                break
            continue
        consecutive = 0

        if printed < PRINT_RAW_FIRST:
            prob_str = ", ".join(f"{lbl}={p:.3f}" for lbl, p in zip(LABELS, probs))
            print(
                f"\nEXAMPLE {printed + 1}:\n{user_prompt}\n"
                f"-> {prob_str} | predicted = {label} (conf={confidence:.3f})\n"
            )
            printed += 1

        rec = {
            "car_i": c_i,
            "road_i": r_i,
            "suitability_label": label,
            "confidence": round(confidence, 4),
            "normalized_confidence": round(norm_conf, 4),
            "prob_good": round(float(probs[0]), 4),
            "prob_better": round(float(probs[1]), 4),
            "prob_best": round(float(probs[2]), 4),
        }
        records.append(rec)
        n_new += 1
        if n_new % CHECKPOINT_INTERVAL == 0:
            pd.DataFrame(records).to_csv(CHECKPOINT_FILE, index=False)

    pd.DataFrame(records).to_csv(CHECKPOINT_FILE, index=False)
    if n_new:
        print(
            f"Labelled {n_new} new pairs in {time.time() - t0:.0f}s "
            f"({(time.time() - t0) / n_new:.2f}s per pair), errors: {errors}"
        )
    return pd.DataFrame(records)


def create_output(car_cfg, road_cfg, labels, wanted_pairs):
    wanted = set(wanted_pairs)
    labels = labels[[(int(a), int(b)) in wanted for a, b in zip(labels["car_i"], labels["road_i"])]]
    cars = car_cfg.iloc[labels["car_i"].astype(int)].reset_index(drop=True)
    roads = road_cfg.iloc[labels["road_i"].astype(int)][[POT, SB, UN]].reset_index(drop=True)
    keep = [
        "suitability_label",
        "confidence",
        "normalized_confidence",
        "prob_good",
        "prob_better",
        "prob_best",
    ]
    out = pd.concat([cars, roads, labels[keep].reset_index(drop=True)], axis=1)

    out.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {OUTPUT_FILE}: {out.shape}")
    print("\nLabel distribution:\n", out["suitability_label"].value_counts().to_string())
    print("\nMean confidence per predicted label:\n", out.groupby("suitability_label")["confidence"].mean().round(3).to_string())
    haz = (out[POT] + out[SB] + out[UN]).clip(upper=4)
    print("\nLabel breakdown by road hazard level (0..4+):\n", pd.crosstab(haz, out["suitability_label"]).to_string())
    return out


def main():
    car_cfg, road_cfg = load_data()
    pairs = make_pairs(car_cfg, road_cfg, N_PAIRS)
    judge = initialize_model()
    labels = generate_labels(judge, car_cfg, road_cfg, pairs)
    create_output(car_cfg, road_cfg, labels, pairs)


if __name__ == "__main__":
    main()