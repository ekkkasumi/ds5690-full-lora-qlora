"""Resume-safe v2 test runner; writes only under PRIVATE_OUT/test-v2."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from report import report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["test"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Private evaluation root")
    parser.add_argument("--batch", default=16, type=int)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    if out == root or root in out.parents:
        parser.error("Choose a private output folder outside the shared root")
    if args.batch < 1:
        parser.error("batch must be positive")
    length = json.loads((out / "length.json").read_text())
    if length["cap"] != 512 or length["validation_rows"] != 48:
        parser.error("Review the complete cap-512 smoke run before test")
    for method in ("base", "full", "lora", "qlora"):
        files = list((out / "val-512").glob(f"smoke-{method}-*.jsonl"))
        if len(files) != 1 or len(files[0].read_text().splitlines()) != 12:
            parser.error(f"Incomplete smoke run for {method}")

    dest = out / "test-v2"
    dest.mkdir(parents=True, exist_ok=True)

    def execute(task, method, seed):
        cmd = [sys.executable, str(Path(__file__).with_name("run.py")),
               "--task", task, "--method", method, "--seed", str(seed),
               "--root", str(root), "--out", str(dest),
               "--batch", str(args.batch), "--cap", "512"]
        started = time.monotonic()
        result = subprocess.run(cmd, stderr=subprocess.PIPE, text=True)
        with (dest / "attempts.jsonl").open("a") as file:
            file.write(json.dumps(dict(command=cmd, seconds=time.monotonic()-started,
                                       exit=result.returncode,
                                       error=result.stderr[-4000:] if result.returncode else None)) + "\n")
        if result.returncode:
            print(result.stderr[-4000:], file=sys.stderr)
        return result.returncode == 0

    for task, methods in (("mmlu", ("base", "nf4base", "full", "lora", "qlora")),
                          ("gsm", ("base", "full", "lora", "qlora"))):
        for method in methods:
            for seed in ([0] if method in ("base", "nf4base") else [0, 1]):
                if not execute(task, method, seed):
                    report(dest)
                    raise SystemExit("Review test-v2/attempts.jsonl and resume.")
                report(dest)


if __name__ == "__main__":
    main()
