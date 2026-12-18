"""Synthetic tiered answers: can a field's settling depth choose how much
it says?

Every prompt is answered at every tier, and a shorter answer is a prefix of
a longer one: the tiers agree, and only the number of sentences the field
commits to separates them. Each tier becomes a garden of its own, and
``train.py --band-garden`` anchors a band on one tier's garden only. At
generation time nothing in the prompt names the tier; the depth alone has to
decide. The statements the answers are built of are all plainly true, so the
bank doubles as a first small set of facts for a truth verifier.

    python3 -m nca_lm.tiers --out-dir data/tiers --prompts 20000
"""

import argparse
import json
import os
import random
import sys

# Things that are something, four or more each so a prompt can draw four.
THINGS = {
    "red": ("a fire hydrant", "a stop sign", "a ripe tomato", "a rose",
            "a strawberry", "a cardinal", "a brick wall", "a cherry"),
    "blue": ("the ocean", "a clear daytime sky", "a blueberry", "a sapphire",
             "a robin's egg", "a pair of denim jeans", "a cornflower",
             "the ink in a blue pen"),
    "green": ("grass", "a lime", "a frog", "a four-leaf clover", "a cucumber",
              "an unripe banana", "a Christmas tree", "a caterpillar"),
    "yellow": ("the sun", "a banana", "a lemon", "a canary", "a school bus",
               "a dandelion", "a rubber duck", "mustard"),
    "orange": ("a pumpkin", "a carrot", "an orange", "a traffic cone",
               "a tiger", "a sunset", "cheddar cheese", "a monarch butterfly"),
    "purple": ("a grape", "a plum", "a violet", "a lavender flower",
               "an eggplant", "an amethyst", "a red cabbage", "a fig"),
    "pink": ("a flamingo", "a pig", "a cherry blossom", "bubblegum",
             "cotton candy", "a shrimp fresh off the grill",
             "the inside of a salmon", "a ballet slipper"),
    "brown": ("a bear", "a tree trunk", "a bar of chocolate",
              "a cardboard box", "a coffee bean", "a potato", "a squirrel",
              "a leather boot"),
    "black": ("a crow", "a tire", "coal", "a grand piano", "a panther",
              "ground pepper", "a raven", "a widow's dress"),
    "white": ("snow", "a cloud", "a polar bear", "milk", "a sheet of paper",
              "a swan", "a lily", "a tooth"),
    "round": ("a ball", "a coin", "the full moon", "a wheel", "a pizza",
              "an orange", "a marble", "a button"),
    "flat": ("a pancake", "a sheet of paper", "a table top", "a calm lake",
             "a plank", "a floor tile", "a cracker", "a closed book"),
    "sharp": ("a knife", "a needle", "a razor", "a cactus spine", "a thorn",
              "a pair of scissors", "an ice pick", "a broken bottle's edge"),
    "soft": ("a pillow", "a kitten's fur", "a sponge", "a marshmallow",
             "a blanket", "a ripe peach", "a ball of cotton", "a plush toy"),
    "hard": ("a rock", "a diamond", "a brick", "a hammer's head", "concrete",
             "an ice cube", "a walnut shell", "a bone"),
    "smooth": ("silk", "a window pane", "a polished stone", "a bar of soap",
               "a mirror", "a river pebble", "a stick of butter", "a balloon"),
    "rough": ("sandpaper", "a tree's bark", "a cat's tongue", "gravel",
              "a cinder block", "a shark's skin", "a metal file",
              "a corn cob"),
    "wet": ("rain", "the sea", "a soaked towel", "morning dew",
            "a water balloon", "a dog fresh out of a bath", "melting ice",
            "a slip and slide"),
    "dry": ("desert sand", "toast", "a chalkboard eraser", "a towel off the line",
            "a saltine cracker", "a fallen autumn leaf", "an old bone",
            "a block of lumber in a shed"),
    "hot": ("a stove burner", "lava", "a cup of fresh coffee",
            "the desert at noon", "a frying pan", "a jalapeno",
            "a summer sidewalk", "the surface of the sun"),
    "cold": ("ice", "a glacier", "a snowball", "the inside of a freezer",
             "a winter wind", "a popsicle", "a soda from the fridge",
             "a night on the far side of the moon"),
    "loud": ("a thunderclap", "a fire alarm", "a jet engine", "a rock concert",
             "a car horn", "a firework", "a crowd at a stadium",
             "a dog barking at the mail carrier"),
    "quiet": ("a library", "a whisper", "falling snow", "a sleeping cat",
              "a museum at closing time", "a mouse's footsteps",
              "a breeze at dawn", "an empty church"),
    "fast": ("a cheetah", "a race car", "a jet plane", "a bullet",
             "lightning", "a rocket", "a peregrine falcon", "a speedboat"),
    "slow": ("a snail", "a turtle", "a sloth", "the flow of a glacier",
             "traffic at rush hour", "a parade float", "a caterpillar",
             "a lazy river"),
    "heavy": ("an elephant", "a boulder", "a piano", "a loaded truck",
              "a hippopotamus", "a bank vault's door", "an anvil",
              "a bag of cement"),
    "light": ("a feather", "a balloon", "a soap bubble", "a snowflake",
              "a fallen leaf", "a sheet of tissue paper", "a dandelion seed",
              "a mote of dust"),
    "sweet": ("honey", "a strawberry", "a candy cane", "maple syrup",
              "a ripe banana", "a sugar cube", "a chocolate bar", "a peach"),
    "sour": ("a lemon", "a lime", "a pickle", "a green apple", "vinegar",
             "a sour gummy worm", "plain yogurt", "a grapefruit"),
    "salty": ("the sea", "a potato chip", "a pretzel", "soy sauce", "bacon",
              "a saltine cracker", "tears", "buttered popcorn from a theater"),
    "bitter": ("black coffee", "dark chocolate", "a grapefruit's peel",
               "a raw cocoa nib", "a kale leaf", "tonic water", "aspirin",
               "unsweetened baker's chocolate"),
}
NAMES = ("Ada", "Ben", "Cleo", "Dev", "Esha", "Finn", "Gita", "Hugo",
         "Iris", "Jonas", "Kira", "Liam", "Mira", "Noor", "Omar", "Priya",
         "Quinn", "Rosa", "Sam", "Tara", "Ulric", "Vera", "Wren", "Yusuf")
TIERS = (1, 2, 4)
ITEMS_PER_PROMPT = 4


def sentence(item: str, attribute: str) -> str:
    """One plainly true statement, capitalised and closed."""
    return f"{item[0].upper()}{item[1:]} is {attribute}."


def prompt_text(name: str, attribute: str) -> str:
    return f"Q: {name} asks: name things that are {attribute}.\nA:"


def make_prompts(rng: random.Random, n: int, things: dict = THINGS) -> list:
    """``n`` prompts, each with its four items in its own order and its
    answer at every tier. Two prompts can share an attribute and still be
    different questions: the name, the items or their order differs."""
    out = []
    attributes = sorted(things)
    for _ in range(n):
        attribute = rng.choice(attributes)
        items = rng.sample(things[attribute], ITEMS_PER_PROMPT)
        out.append({"attribute": attribute, "items": items,
                    "prompt": prompt_text(rng.choice(NAMES), attribute),
                    "answers": {t: " ".join(sentence(item, attribute)
                                            for item in items[:t])
                                for t in TIERS}})
    return out


def tier_documents(prompts: list, tier: int) -> list[str]:
    """One text per prompt for one tier: the question and its tier answer."""
    return [f"{p['prompt']} {p['answers'][tier]}" for p in prompts]


def load_prompts(path: str) -> list:
    """Prompts as ``build`` wrote them. JSON turns the tier keys of
    ``answers`` into strings; they are integers again here."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                p["answers"] = {int(t): a for t, a in p["answers"].items()}
                out.append(p)
    return out


def write_garden(texts: list, tokenizer, out_dir: str, shard_tokens: int,
                 log=print) -> dict:
    """``texts`` as token shards: each a document closed by ``<|eos|>``."""
    import numpy as np
    from nca_lm.code_garden import ShardWriter
    eos = tokenizer.token_to_id("<|eos|>")
    writer = ShardWriter(out_dir, shard_tokens)
    for text in texts:
        writer.add(tokenizer.encode(text, add_special_tokens=False).ids + [eos])
    writer.close()
    info = {"dir": out_dir, "shards": writer.n_shards, "tokens": writer.total}
    log(f"{out_dir}: {writer.n_shards} shards, {writer.total:,} tokens")
    return info


def split_prompts(prompts: int, seed: int,
                  holdout_share: float = 0.05) -> tuple[list, list]:
    """The corpus's ``(holdout, train)`` prompts, in its order, from its
    seed: the same call that made the corpus, so a training prompt can be
    told back exactly, and never turns up in a holdout."""
    rng = random.Random(seed)
    all_prompts = make_prompts(rng, prompts)
    rng.shuffle(all_prompts)
    n_hold = max(1, round(prompts * holdout_share))
    return all_prompts[:n_hold], all_prompts[n_hold:]


def build(out_dir: str, prompts: int, seed: int, vocab: int = 512,
          shard_tokens: int = 65536, holdout_share: float = 0.05,
          tiers=TIERS, log=print) -> dict:
    """The tier gardens under ``out_dir`` and a manifest describing them.

    The holdout is a share of the *prompts*, so the same question is never
    in one tier's training data and another's holdout.
    """
    from nca_lm.data import train_tokenizer
    holdout, train = split_prompts(prompts, seed, holdout_share)

    os.makedirs(out_dir, exist_ok=True)
    tok_path = os.path.join(out_dir, "tokenizer.json")
    texts = [text for tier in tiers for text in tier_documents(train, tier)]
    tokenizer = train_tokenizer("\n\n".join(texts), vocab_size=vocab,
                                path=tok_path)
    log(f"tokenizer: {tokenizer.get_vocab_size():,} tokens")

    gardens = {}
    for tier in tiers:
        tier_dir = os.path.join(out_dir, f"tier{tier}")
        gardens[str(tier)] = {
            "train": write_garden(tier_documents(train, tier), tokenizer,
                                  tier_dir, shard_tokens, log=log),
            "holdout": write_garden(tier_documents(holdout, tier), tokenizer,
                                    os.path.join(tier_dir, "holdout"),
                                    shard_tokens, log=log),
        }
    manifest = {
        "seed": seed, "tiers": list(tiers), "items_per_prompt": ITEMS_PER_PROMPT,
        "prompts": {"train": len(train), "holdout": len(holdout)},
        "tokenizer": "tokenizer.json", "gardens": gardens,
    }
    with open(os.path.join(out_dir, "tiers.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(out_dir, "holdout_prompts.jsonl"), "w") as f:
        for p in holdout:
            f.write(json.dumps(p) + "\n")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prompts", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--shard-tokens", type=int, default=65536)
    args = ap.parse_args()
    manifest = build(args.out_dir, args.prompts, args.seed, vocab=args.vocab,
                     shard_tokens=args.shard_tokens)
    print(f"prompts: {manifest['prompts']['train']:,} train, "
          f"{manifest['prompts']['holdout']:,} holdout")
    return 0


if __name__ == "__main__":
    sys.exit(main())
