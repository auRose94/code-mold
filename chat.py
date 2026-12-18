"""Chat with a trained NCA-LM in a rolling context window.

Each turn renders the transcript, keeps the system prefix plus the newest
whole turns under --context tokens, and settles the field once per turn.
--steps is the depth dial: it overrides the settling depth for every turn
instead of using the trained one. Models whose generate() lacks the dial
are still served, just without it.

--style picks the rendering: plain role markers (the default), or chatml,
the block format the distilled tiers are written in -- the one a model
taught on the teacher's answers expects. In chatml a turn ends at the
vocabulary's <|im_end|> or <|eos|>; --stop-id names others.

Usage:
    python chat.py --model data/model.pt --transcript chat.jsonl
    python chat.py --message "hello" --message "and then?"   # one-shot
    python chat.py --style chatml --steps 32 --model distilled.pt
"""

import argparse
import os
import sys

from generate import load_model
from nca_lm import chatml
from nca_lm.conversation import (STYLES, Message, append_turn, load_transcript,
                                 reply)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Multi-turn chat with a trained NCA-LM.")
    p.add_argument("--model", type=str, default=None,
                   help="checkpoint path (default: data/model.pt)")
    p.add_argument("--tokenizer", type=str, default=None)
    p.add_argument("--device", type=str, default="cpu",
                   help="cpu unless you ask for cuda")
    p.add_argument("--context", type=int, default=256,
                   help="rolling-window budget in tokens (default 256, "
                        "the training seq_len)")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--steps", type=int, default=None,
                   help="settling depth per turn (the depth dial); "
                        "default: the trained depth")
    p.add_argument("--style", choices=STYLES, default="markers",
                   help="rendering: markers (default), or chatml, the format "
                        "the distilled tiers are written in")
    p.add_argument("--stop-id", type=int, action="append", default=None,
                   help="a token id that ends a turn; repeat for several. "
                        "Default: none with markers; with chatml, <|im_end|> "
                        "and <|eos|> where the vocabulary has them")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--transcript", type=str, default=None,
                   help="JSONL transcript: reloaded at startup, appended "
                        "after every turn")
    p.add_argument("--message", type=str, action="append", default=None,
                   help="one-shot turn; repeat for several (no REPL)")
    return p


def _run_turn(model, tok, history: list[Message], user_text: str,
              settings: dict, turn_no: int,
              transcript_path: str | None) -> list[Message]:
    r = reply(model, tok, history, user_text, **settings)
    print(r.text)
    # The trace lives on stderr so a run leaves its token accounting
    # separable from the conversation itself.
    print(f"[chat] turn {turn_no}: prompt={r.prompt_tokens} "
          f"generated={r.generated_tokens} trimmed={r.trimmed_tokens} "
          f"stop={r.stop_reason} steps={r.steps}", file=sys.stderr)
    if transcript_path:
        append_turn(transcript_path, r.new_history[-2:])
    return r.new_history


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model, tok = load_model(args.model, args.device,
                            tokenizer_path=args.tokenizer)
    history: list[Message] = []
    if args.transcript and os.path.exists(args.transcript):
        history = load_transcript(args.transcript)
        print(f"[chat] reloaded {len(history)} messages from "
              f"{args.transcript}", file=sys.stderr)
    stops = args.stop_id
    if stops is None and args.style == "chatml":
        stops = chatml.stop_ids(tok) or None
    settings = {"context_tokens": args.context,
                "max_new_tokens": args.max_new_tokens,
                "steps": args.steps, "temperature": args.temperature,
                "top_k": args.top_k, "seed": args.seed,
                "stop_ids": stops, "style": args.style}

    turn_no = 0
    if args.message:
        for user_text in args.message:
            turn_no += 1
            history = _run_turn(model, tok, history, user_text, settings,
                                turn_no, args.transcript)
    else:
        # REPL over stdin; piped stdin gets the same loop without prompts,
        # which is also how the loop is exercised without a terminal.
        interactive = sys.stdin.isatty()
        if interactive:
            print("[chat] type a line; empty skips, Ctrl-D exits",
                  file=sys.stderr)
        while True:
            try:
                line = input("you> ") if interactive \
                    else sys.stdin.readline()
            except (EOFError, KeyboardInterrupt):
                if interactive:
                    print(file=sys.stderr)
                break
            if not line:  # EOF on piped stdin
                break
            if not line.strip():
                continue
            turn_no += 1
            history = _run_turn(model, tok, history, line.rstrip("\n"),
                                settings, turn_no, args.transcript)
    return 0


if __name__ == "__main__":
    sys.exit(main())
