"""Build OfferLab from the public challenge CSV, or rebuild the UI from aggregates."""
import argparse
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import random
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
SOURCE = ("https://raw.githubusercontent.com/AdityaDabrase/ab-testing-email-marketing/"
          "5866d7e8b50f46239c80d0ffa543fda501939ecc/data/raw/hillstrom.csv")
DIGEST = "27bab8c5d3669f26ec08ebb50a0a78317542f29501156f2e2af6781fab4cd7e2"
ARMS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
SEED = 2026


def empty():
    return dict(n=0, visits=0, orders=0, cents=0, squares=0)


def summarize(raw):
    raw = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Expected the original 64,000-row Hillstrom experiment in file order.")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    if len(rows) != 64000:
        raise ValueError("Incomplete experiment")
    # Membership needs only source position. Neither assignment nor outcome affects the split.
    indices = list(range(len(rows)))
    random.Random(SEED).shuffle(indices)
    groups = [dict(train=[empty() for _ in ARMS], test=[empty() for _ in ARMS])
              for _ in range(8)]
    for position, index in enumerate(indices):
        r = rows[index]
        months, prior, new = int(r["recency"]), Decimal(r["history"]), int(r["newbie"])
        visit, order, cents = int(r["visit"]), int(r["conversion"]), Decimal(r["spend"]) * 100
        if not (1 <= months <= 12 and prior >= 0 and new in (0, 1) and
                0 <= order <= visit <= 1 and cents >= 0 and cents == int(cents)
                and bool(cents) == bool(order)):
            raise ValueError(f"Check data line {index + 2}")
        group = 4 * (months > 6) + 2 * (prior >= 200) + new
        part = "train" if position < 32000 else "test"
        cell = groups[group][part][ARMS.index(r["segment"])]
        cell["n"] += 1
        cell["visits"] += visit
        cell["orders"] += order
        cell["cents"] += int(cents)
        cell["squares"] += int(cents) ** 2
    if min(a["n"] for group in groups for part in group.values() for a in part) < 2:
        raise ValueError("Each cell needs at least two observations")
    return groups


def build():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--csv", type=Path, help="Local copy of the challenge data")
    src.add_argument("--download", action="store_true", help="Read the pinned CSV into memory")
    args = parser.parse_args()
    data = HERE / "summary.json"
    if args.csv or args.download:
        if args.download:
            with urlopen(SOURCE, timeout=60) as response:
                raw = response.read()
        else:
            raw = args.csv.read_bytes()
        data.write_text(json.dumps(summarize(raw), indent=2) + "\n", encoding="utf-8")
    html = (HERE / "view.html").read_text(encoding="utf-8")
    js = (HERE / "engine.js").read_text(encoding="utf-8")
    payload = json.dumps(json.loads(data.read_text()), separators=(",", ":")).replace("<", "\\u003c")
    html = html.replace("/*ENGINE*/", js).replace("/*AGGREGATES*/", payload)
    (HERE / "OfferLab.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build()
