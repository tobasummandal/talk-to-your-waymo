"""Talk to the whole system in a terminal: emotion estimate, memory and X-CPS together.

    ../xcps-shared/.venv/bin/python -m integration.demo --scene red_light --model sol
    > @7.2 Why did the car keep its speed?        ask at 7.2 s into the drive
    > Is the car behind us going to hit us??     ask 1 s after the previous question
    > /override anxious                          pin the passenger's state (/override off clears)

`--model offline` needs no API key (rule-based stand-in answers). Speech input is not wired here:
Justin's SpeechPipeline produces a SpeechTurn, which `Session.ask_spoken` takes.
"""

from __future__ import annotations

import argparse
import re

from integration.session import Session


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", default="red_light")
    parser.add_argument("--model", default="sol", help="sol, gpt-4o or offline")
    parser.add_argument("--fast", action="store_true", help="cheap attribution, for trying things out")
    parser.add_argument("--no-emotion", action="store_true")
    args = parser.parse_args(argv)

    session = Session(args.scene, args.model, emotion=not args.no_emotion, fast=args.fast, log=print)
    clock = 1.0
    print(f"{args.scene}: {session.ctx.num_frames * session.ctx.dt_s:.1f} s drive. Ctrl-D to quit.")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            print()
            return 0
        if not line:
            continue
        if line.startswith("/override"):
            state = line.split()[-1]
            if session.estimator:
                session.estimator.set_override(None if state == "off" else state)
            print(f"override: {state}")
            continue
        at = re.match(r"@(\d+(?:\.\d+)?)\s+(.*)", line)
        clock, text = (float(at.group(1)), at.group(2)) if at else (clock + 1.0, line)
        reply = session.ask(text, clock)
        emotion = reply["emotion"]
        if emotion:
            print(f"[{clock:.1f} s | passenger seems {emotion['state']} ({emotion['confidence']:.2f}), "
                  f"answering in the {emotion['style']} style]")
        about = reply["about"]
        who = f"agent {about['agent']}" if about["agent"] is not None else "the ego car"
        print(f"[about {who} at {about['seconds']} s | {reply['latency_s']:.1f} s, "
              f"${reply['cost_usd']:.4f}]")
        if reply["update"]:
            print(f"[{reply['update']}]")
        print(reply["answer"] or f"({reply['status']})")


if __name__ == "__main__":
    raise SystemExit(main())
