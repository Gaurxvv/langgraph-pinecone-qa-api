#!/usr/bin/env python
"""Self-test runner: POSTs each question in self_test.json to a running API
instance and checks whether the expected source file(s) show up in the
citations (or, for out-of-corpus questions, that no citations came back).

Usage:
    python eval/run_self_test.py [--base-url http://localhost:8000] [--file eval/self_test.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


def eval_case(case: dict, base_url: str) -> tuple[dict, bool, set, set, str]:
    resp = requests.post(f"{base_url}/ask", json={"question": case["question"]})
    resp.raise_for_status()
    data = resp.json()
    cited_sources = {c.get("source") for c in data.get("citations", [])}
    expected = set(case.get("expected_sources", []))
    ok = bool(expected & cited_sources) if expected else not cited_sources
    return case, ok, expected, cited_sources, data.get("answer", "")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--file", default=str(Path(__file__).parent / "self_test.json"))
    parser.add_argument("--concurrency", type=int, default=5, help="Number of parallel request threads")
    args = parser.parse_args()

    cases = json.loads(Path(args.file).read_text())
    passed = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(eval_case, case, args.base_url): case for case in cases}
        for future in as_completed(futures):
            case, ok, expected, cited_sources, answer = future.result()
            passed += ok
            print(f"[{'PASS' if ok else 'FAIL'}] {case['question']}", flush=True)
            print(f"    expected sources: {expected or '(none -- out-of-corpus)'}", flush=True)
            print(f"    cited sources:    {cited_sources}", flush=True)
            print(f"    answer:           {answer[:160]}", flush=True)
            print(flush=True)

    print(f"{passed}/{len(cases)} passed", flush=True)


if __name__ == "__main__":
    main()
