"""Validation-only GSM8K parser audit; does not alter the evaluation harness.

Run with ``python gsm8k_parser_candidate.py PRIVATE_OUT``. The script reads only
PRIVATE_OUT/val-512/smoke-*.jsonl and writes no files. Freeze a scoring rule
before applying it to the untouched GSM8K test set.
"""

import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path


NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
NEXT_QUESTION = re.compile(r"(?im)^[ \t]*(?:Question:|\[Question\])")
HASH_ANSWER = re.compile(rf"(?m)^[ \t]*####[ \t]*\$?[ \t]*({NUMBER})(?![\d,])")
EXPLICIT_ANSWER = re.compile(
    rf"(?i)\b(?:the[ \t]+answer[ \t]+is|final[ \t]+answer[ \t]*[:：])[ \t]*\$?[ \t]*({NUMBER})(?![\d,])"
)


def normalize_number(value):
    """Canonicalize numeric strings without rounding or tolerance."""
    try:
        result = Decimal(str(value).replace(",", "").strip())
    except InvalidOperation:
        return None
    if not result.is_finite():
        return None
    rendered = format(result, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return "0" if rendered in ("-0", "+0") else rendered


def parse_first_answer(raw):
    """Return (number, evidence_type, first_answer_text).

    A run-on model may generate another question after answering the supplied
    one. Only the text before that next question is eligible for scoring.
    """
    first = NEXT_QUESTION.split(raw, maxsplit=1)[0]
    for pattern, evidence in ((HASH_ANSWER, "####"), (EXPLICIT_ANSWER, "explicit_final_answer")):
        matches = list(pattern.finditer(first))
        if matches:
            return normalize_number(matches[-1].group(1)), evidence, first
    return None, "unparsed", first


def self_test():
    assert normalize_number("-1,234.50") == "-1234.5"
    assert normalize_number("000.00") == "0"
    assert parse_first_answer("work\n#### 42.\nQuestion: next\n#### 99")[:2] == ("42", "####")
    assert parse_first_answer("work. The answer is 1,200.\n[Question] next")[:2] == (
        "1200", "explicit_final_answer"
    )
    assert parse_first_answer("2 + 2 = 4.\nQuestion: next")[:2] == (None, "unparsed")


def audit(private_out):
    self_test()
    methods = ("base", "full", "lora", "qlora")
    rows_by_method = {}
    for method in methods:
        files = list((private_out / "val-512").glob(f"smoke-{method}-*.jsonl"))
        if len(files) != 1:
            raise ValueError(f"Expected one smoke JSONL for {method}; found {len(files)}")
        rows = [json.loads(line) for line in files[0].read_text().splitlines()]
        if len(rows) != 12 or len({r["id"] for r in rows}) != 12:
            raise ValueError(f"Incomplete or duplicate validation rows for {method}")
        rows_by_method[method] = rows

    ids = {r["id"] for r in rows_by_method["base"]}
    gold = {r["id"]: normalize_number(r["gold"]) for r in rows_by_method["base"]}
    for method, rows in rows_by_method.items():
        if {r["id"] for r in rows} != ids:
            raise ValueError(f"Validation IDs differ for {method}")
        if {r["id"]: normalize_number(r["gold"]) for r in rows} != gold:
            raise ValueError(f"Gold answers differ for {method}")

    for method, rows in rows_by_method.items():
        parsed = []
        for row in rows:
            pred, evidence, first = parse_first_answer(row["raw"])
            parsed.append((row, pred, evidence, first))
        print(json.dumps(dict(method=method, rows=len(rows),
                              marker=sum(e == "####" for _, _, e, _ in parsed),
                              explicit_answer=sum(e == "explicit_final_answer" for _, _, e, _ in parsed),
                              unparsed=sum(p is None for _, p, _, _ in parsed),
                              hit_cap=sum(r["hit_cap"] for r, _, _, _ in parsed)),
                         ensure_ascii=False))
        # Show every fallback for manual review; no test data are read or written.
        for row, pred, evidence, first in parsed:
            if evidence != "####":
                print(json.dumps(dict(method=method, id=row["id"], gold=gold[row["id"]],
                                      prediction=pred, evidence=evidence, hit_cap=row["hit_cap"],
                                      first_answer=first[:500]), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_out", type=Path)
    audit(parser.parse_args().private_out)
