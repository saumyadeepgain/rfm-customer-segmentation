"""Recompute scenario estimates directly from the original rows, independently of summary.json."""
import csv
from math import isclose, sqrt
from pathlib import Path
import random
from statistics import mean, variance, NormalDist
import json
import subprocess
import sys

with Path(sys.argv[1]).open(encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
random.Random(2026).shuffle(rows)
arms = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
buckets = {}
for i, r in enumerate(rows):
    group = (int(r["recency"]) > 6, float(r["history"]) >= 200, r["newbie"])
    bucket = buckets.setdefault(group, [[[] for _ in arms] for _ in range(2)])
    bucket[int(i >= 32000)][arms.index(r["segment"])].append(float(r["spend"]))

critical = NormalDist().inv_cdf(1 - .05 / 12)
code = """
const e=require('./engine.js'),g=require('./summary.json');
const m=Number(process.argv[1]),c=Number(process.argv[2]);
const ps=[0,1,2,3].map(p=>e.estimate(g,m,c,p));
console.log(JSON.stringify(ps.flatMap(a=>ps.map(b=>e.compare(g,a,b,m)))));
"""
for margin, cost in [(.40,.02),(.0,.1),(.8,.25),(.5,.6)]:
    result = subprocess.check_output(["node","-e",code,str(margin),str(cost)],
                                     cwd=Path(__file__).resolve().parent)
    for index, observed in enumerate(json.loads(result)):
        contrast = var = 0
        for train, test in buckets.values():
            choose = max(range(3), key=lambda a: margin * mean(train[a]) - cost * bool(a))
            options = [0, 1, 2, choose]
            left, right = options[index // 4], options[index % 4]
            if left == right:
                continue
            weight = sum(map(len, test)) / 32000
            contrast += weight * (margin * (mean(test[left]) - mean(test[right]))
                                  - cost * (bool(left) - bool(right)))
            var += (weight * margin)**2 * sum(variance(test[k]) / len(test[k]) for k in (left, right))
        for name, value in (("net", contrast), ("lo", contrast-critical*sqrt(var)),
                            ("hi", contrast+critical*sqrt(var))):
            if not isclose(value, observed[name], abs_tol=1e-10):
                raise ValueError((margin, cost, index, name, value, observed[name]))
    print("PASS all 16 contrasts from individual observations", margin, cost)
