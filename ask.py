"""Ask one question from the terminal.

python ask.py "What stage is Patient A's kidney disease?"
python ask.py "..." --simulate tool_timeout     (or bad_json) to demo error handling
"""
import argparse
import sys

from service import Service

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")      # avoids crashes in Windows terminals
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--prompt", choices=["v1", "v2", "v3"], default="v3")
    parser.add_argument("--simulate", choices=["tool_timeout", "bad_json"], default="")
    args = parser.parse_args()
    print(Service().ask(args.question, args.prompt, args.simulate).model_dump_json(indent=2))
