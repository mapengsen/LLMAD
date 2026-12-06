#!/usr/bin/env python
"""Step 1.1 of LLMAD: send a task prompt to an LLM through its API and save the raw answers.

Every request is an independent conversation that contains only the prompt.
Each answer is saved unchanged as ``response_XXXX.txt`` in the output folder,
together with one line of metadata in ``responses.jsonl``. Step 1.2
(``generation/process.py``) turns these raw answers into a labeled table, so it
can be re-run without calling the API again.

The script uses the OpenAI Python client and works with any API that offers the
OpenAI-compatible chat-completions endpoint (set ``--base_url`` for providers
other than OpenAI). Existing answers are kept: re-running the same command only
sends the requests that are still missing.

Example:
    export OPENAI_API_KEY=...
    python generation/generate.py \
        --prompt prompts/enhancers.txt \
        --model <llm_name> \
        --num_requests <K> \
        --output_dir generated/enhancers/raw
"""

import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Send a prompt to an LLM API and save the raw answers.")
    p.add_argument("--prompt", required=True, help="text file that holds the prompt")
    p.add_argument("--model", required=True, help="model name used by the API")
    p.add_argument("--output_dir", required=True, help="folder for the raw answers")
    p.add_argument("--num_requests", type=int, default=1,
                   help="number of independent requests (conversations) to send")
    p.add_argument("--base_url", default=None,
                   help="base URL of an OpenAI-compatible API (default: OpenAI, or $OPENAI_BASE_URL)")
    p.add_argument("--api_key_env", default="OPENAI_API_KEY",
                   help="name of the environment variable that holds the API key")
    p.add_argument("--system", default=None, help="optional system message")
    p.add_argument("--temperature", type=float, default=None,
                   help="sampling temperature (default: the API's default)")
    p.add_argument("--max_tokens", type=int, default=None,
                   help="limit on the number of output tokens (default: the API's default)")
    p.add_argument("--token_param", choices=["max_completion_tokens", "max_tokens"],
                   default="max_completion_tokens",
                   help="name of the output-token limit field expected by the API")
    p.add_argument("--timeout", type=float, default=1800, help="timeout of one request in seconds")
    p.add_argument("--retries", type=int, default=5, help="retries per request after an API error")
    return p.parse_args()


def build_client(args):
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("The 'openai' package is missing: pip install -r requirements.txt")
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        sys.exit(f"Set the API key in the environment variable {args.api_key_env}.")
    kwargs = {"api_key": api_key, "timeout": args.timeout, "max_retries": 0}
    if args.base_url:
        kwargs["base_url"] = args.base_url
    return OpenAI(**kwargs)


def ask(client, args, messages):
    """Send one request; retry with exponential back-off on errors."""
    request = {"model": args.model, "messages": messages}
    if args.temperature is not None:
        request["temperature"] = args.temperature
    if args.max_tokens is not None:
        request[args.token_param] = args.max_tokens
    for attempt in range(args.retries + 1):
        try:
            return client.chat.completions.create(**request)
        except Exception as err:  # network errors, rate limits, server errors
            if attempt == args.retries:
                raise
            wait = min(60, 2 ** attempt * 5)
            print(f"  API error ({type(err).__name__}: {err}); retry in {wait} s", file=sys.stderr)
            time.sleep(wait)


def usage_dict(usage):
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    return dict(usage)


def main():
    args = parse_args()
    prompt = Path(args.prompt).read_text(encoding="utf-8").strip()
    if not prompt:
        sys.exit(f"The prompt file {args.prompt} is empty.")
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "responses.jsonl"

    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": prompt})

    client = build_client(args)
    n_new = 0
    for i in range(args.num_requests):
        out_file = out_dir / f"response_{i:04d}.txt"
        if out_file.exists():
            print(f"[{i + 1}/{args.num_requests}] {out_file.name} exists, skipped")
            continue
        print(f"[{i + 1}/{args.num_requests}] requesting {args.model} ...")
        t0 = time.time()
        response = ask(client, args, messages)
        choice = response.choices[0]
        text = choice.message.content or ""

        # write to a temporary file first, so an interrupted run never leaves a half-written answer
        tmp = out_file.with_name(out_file.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, out_file)

        record = {
            "file": out_file.name,
            "model": getattr(response, "model", args.model),
            "requested_model": args.model,
            "finish_reason": choice.finish_reason,
            "usage": usage_dict(getattr(response, "usage", None)),
            "prompt_file": str(args.prompt),
            "prompt_sha256": prompt_sha256,
            "seconds": round(time.time() - t0, 1),
            "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }
        with open(meta_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        n_new += 1
        print(f"  saved {out_file.name} ({len(text):,} characters, finish_reason={choice.finish_reason})")
        if choice.finish_reason == "length":
            print("  warning: the answer was cut off by the output-token limit; "
                  "raise --max_tokens or ask for fewer sequences per request", file=sys.stderr)

    print(f"Done: {n_new} new answer(s) in {out_dir}")


if __name__ == "__main__":
    main()
