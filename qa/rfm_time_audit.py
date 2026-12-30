"""Cutoff-safe temporal RFM audit; synthetic demo or authorized local invoices.

The existing descriptive RFM pipeline remains unchanged. This add-on exports
aggregate-only results; no campaign effect or calibrated confidence is claimed.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

REQUIRED = ("CustomerID", "InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice")
METRICS = ("Recency", "Frequency", "MonetaryValue")
ABSENT = "Not in follow-up lookback"
MAX_ROWS = 1_000_000


def calendar_cutoff(value) -> pd.Timestamp:
    """Use explicit local calendar midnight; no offset inference."""
    if isinstance(value,(int,float,bool,np.number)):
        raise ValueError("Cutoffs must be local calendar dates (YYYY-MM-DD).")
    try:
        t = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise ValueError("Cutoffs must be local calendar dates (YYYY-MM-DD).") from exc
    if pd.isna(t) or t.tzinfo is not None or t != t.normalize():
        raise ValueError("Cutoffs must be timezone-naive local calendar midnights.")
    return t


def clean_lines(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    if frame.columns.has_duplicates or not set(REQUIRED).issubset(frame.columns):
        raise ValueError("Input requires each column once: " + ", ".join(REQUIRED))
    if len(frame) > MAX_ROWS:
        raise ValueError(f"Prototype supports at most {MAX_ROWS:,} invoice rows.")
    d = frame.loc[:, REQUIRED].copy()
    qa = {"input_rows": len(d)}

    def retain(mask, label):
        nonlocal d
        mask = mask.fillna(False) if hasattr(mask, "fillna") else mask
        new = d.loc[mask].copy()
        qa[label] = len(d) - len(new)
        d = new

    d["CustomerID"] = d["CustomerID"].astype("string").str.strip()
    d["InvoiceNo"] = d["InvoiceNo"].astype("string").str.strip()
    retain(d["CustomerID"].notna() & d["InvoiceNo"].notna()
           & d["CustomerID"].ne("") & d["InvoiceNo"].ne(""), "missing_identity_rows")
    retain(~d["InvoiceNo"].str.upper().str.startswith("C"), "cancelled_rows")
    dates = pd.to_datetime(d["InvoiceDate"], format="mixed", errors="coerce")
    if not pd.api.types.is_datetime64_any_dtype(dates.dtype) or isinstance(dates.dtype, pd.DatetimeTZDtype):
        raise ValueError("InvoiceDate values must use a consistent timezone-naive source calendar.")
    d["InvoiceDate"] = dates
    retain(d["InvoiceDate"].notna(), "invalid_date_rows")
    d["Quantity"] = pd.to_numeric(d["Quantity"], errors="coerce").astype(float)
    d["UnitPrice"] = pd.to_numeric(d["UnitPrice"], errors="coerce").astype(float)
    retain(np.isfinite(d["Quantity"]) & np.isfinite(d["UnitPrice"])
           & d["Quantity"].gt(0) & d["UnitPrice"].gt(0), "nonpositive_or_invalid_value_rows")
    with np.errstate(over="ignore", invalid="ignore"):
        d["GrossLine"] = d["Quantity"] * d["UnitPrice"]
    retain(np.isfinite(d["GrossLine"]) & d["GrossLine"].gt(0), "invalid_gross_rows")
    qa["qualifying_rows"] = len(d)
    return d, {k: int(v) for k, v in qa.items()}


def compute_snapshot(lines: pd.DataFrame, cutoff, lookback_days: int) -> pd.DataFrame:
    """Customer-level features for the half-open [cutoff-lookback, cutoff) only.

    The DataFrame is internal/local analytics output, not a publishable report.
    """
    cutoff = calendar_cutoff(cutoff)
    if type(lookback_days) is not int or not 1 <= lookback_days <= 3650:
        raise ValueError("Lookback must be an integer from 1 to 3650 calendar days.")
    start = cutoff - pd.Timedelta(days=lookback_days)
    history = lines.loc[lines["InvoiceDate"].ge(start) & lines["InvoiceDate"].lt(cutoff)]
    if history.empty:
        return pd.DataFrame(columns=METRICS, index=pd.Index([], name="CustomerID"))
    out = history.groupby("CustomerID", sort=True).agg(
        LastPurchase=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),
        MonetaryValue=("GrossLine", "sum"),
    )
    out["Recency"] = (cutoff - out.pop("LastPurchase").dt.normalize()).dt.days
    out = out.loc[:, METRICS]
    if not np.isfinite(out.to_numpy(dtype=float)).all():
        raise ValueError("RFM aggregation exceeds finite numeric range.")
    return out


def fit_baseline(rfm: pd.DataFrame, k: int, seed: int):
    if type(k) is not int or not 2 <= k <= 10:
        raise ValueError("k must be an integer from 2 to 10.")
    if type(seed) is not int or not 0 <= seed <= 2**32-1:
        raise ValueError("seed must be a nonnegative 32-bit integer.")
    if len(rfm) < k + 1 or len(rfm.drop_duplicates()) < k:
        raise ValueError("Baseline requires at least k+1 customers and k distinct profiles.")
    # Same log1p and standardization as the descriptive pipeline, but fit only at cutoff.
    scaler = StandardScaler()
    z = scaler.fit_transform(np.log1p(rfm.loc[:, METRICS].to_numpy(dtype=float)))
    model = KMeans(n_clusters=k, random_state=seed, n_init=10)
    with threadpool_limits(limits=1):
        model.fit(z)
    if len(set(model.labels_)) < k:
        raise ValueError("Baseline fit has fewer represented groups than requested.")
    # Canonical display labels depend on baseline center recency, then F and M.
    order = sorted(range(k), key=lambda j: (
        model.cluster_centers_[j, 0], -model.cluster_centers_[j, 1],
        -model.cluster_centers_[j, 2], j,
    ))
    names = {j: f"Segment {i+1}" for i, j in enumerate(order)}
    return scaler, model, names


def assign_frozen(rfm: pd.DataFrame, scaler, model, names: dict) -> pd.DataFrame:
    """Frozen baseline assignment and geometric margin (not a probability)."""
    if rfm.empty:
        return pd.DataFrame(columns=["segment", "margin"], index=rfm.index)
    with threadpool_limits(limits=1):
        z = scaler.transform(np.log1p(rfm.loc[:, METRICS].to_numpy(dtype=float)))
        dist = model.transform(z)
        pred = model.predict(z)
    if not np.isfinite(dist).all():
        raise ValueError("Centroid distance exceeds finite numeric range.")
    nearest = np.sort(dist, axis=1)[:, :2]
    margin = np.divide(nearest[:, 1] - nearest[:, 0], nearest[:, 1],
                       out=np.zeros(len(nearest)), where=nearest[:, 1] > 0)
    return pd.DataFrame({"segment":[names[int(j)] for j in pred],
                         "margin":np.clip(margin, 0, 1)}, index=rfm.index)


def repeat_customer_ids(cleaned: pd.DataFrame, cutoff, horizon_days: int) -> set:
    """New distinct qualifying invoice first observed in [cutoff, cutoff+horizon)."""
    cutoff = calendar_cutoff(cutoff)
    if type(horizon_days) is not int or not 1 <= horizon_days <= 3650:
        raise ValueError("Repeat horizon must be an integer from 1 to 3650 calendar days.")
    deadline = cutoff + pd.Timedelta(days=horizon_days)
    first = cleaned.groupby(["CustomerID", "InvoiceNo"], sort=False)["InvoiceDate"].min()
    repeat = first[first.ge(cutoff) & first.lt(deadline)]
    return set(repeat.index.get_level_values("CustomerID"))


def rate(n: int, d: int):
    return n/d if d else None


def run_audit(frame: pd.DataFrame, *, coverage_start, baseline_cutoff, followup_cutoff,
              observation_end, lookback_days: int = 90, repeat_horizon_days: int = 30,
              k: int = 2, seed: int = 42, low_margin_threshold: float = .15) -> dict:
    coverage_start, baseline_cutoff, followup_cutoff, observation_end = map(
        calendar_cutoff, (coverage_start, baseline_cutoff, followup_cutoff, observation_end)
    )
    if not coverage_start < baseline_cutoff < followup_cutoff <= observation_end:
        raise ValueError("Require coverage_start < baseline_cutoff < followup_cutoff <= observation_end.")
    if type(lookback_days) is not int or not 1 <= lookback_days <= 3650:
        raise ValueError("Lookback must be an integer from 1 to 3650 calendar days.")
    if type(repeat_horizon_days) is not int or not 1 <= repeat_horizon_days <= 3650:
        raise ValueError("Repeat horizon must be an integer from 1 to 3650 calendar days.")
    if isinstance(low_margin_threshold,bool) or not isinstance(low_margin_threshold,(int,float)) or not np.isfinite(low_margin_threshold) or not 0 <= low_margin_threshold <= 1:
        raise ValueError("Low-margin threshold must be between 0 and 1.")
    history_start = baseline_cutoff - pd.Timedelta(days=lookback_days)
    if coverage_start > history_start:
        raise ValueError("Baseline lookback is incomplete under the supplied coverage.")
    if observation_end < baseline_cutoff + pd.Timedelta(days=repeat_horizon_days):
        raise ValueError("Repeat outcome horizon is not mature under the supplied coverage.")

    lines, qa = clean_lines(frame)
    covered = lines.loc[lines["InvoiceDate"].ge(coverage_start) & lines["InvoiceDate"].lt(observation_end)].copy()
    qa["qualifying_rows_outside_coverage"] = int(len(lines)-len(covered))
    baseline = compute_snapshot(covered, baseline_cutoff, lookback_days)
    later = compute_snapshot(covered, followup_cutoff, lookback_days)
    scaler, model, names = fit_baseline(baseline, k, seed)
    base_group = assign_frozen(baseline, scaler, model, names)
    later_known = later.loc[later.index.intersection(baseline.index)]
    follow_group = assign_frozen(later_known, scaler, model, names)
    repeat = repeat_customer_ids(covered, baseline_cutoff, repeat_horizon_days)
    labels = [f"Segment {i+1}" for i in range(k)]
    matrix = {a:{b:0 for b in [*labels,ABSENT]} for a in labels}
    present = 0
    same = 0
    repeats = 0
    segments = []
    for a in labels:
        ids = base_group.index[base_group["segment"].eq(a)]
        profile = baseline.loc[ids]
        repeated = sum(uid in repeat for uid in ids)
        repeats += repeated
        related = base_group.loc[ids,"margin"]
        segments.append({
            "segment":a, "customers":len(ids),
            "mean_recency_days":float(profile["Recency"].mean()),
            "mean_distinct_invoices":float(profile["Frequency"].mean()),
            "mean_gross_spend":float(profile["MonetaryValue"].mean()),
            "median_geometric_margin":float(related.median()),
            "low_margin_customers":int((related < low_margin_threshold).sum()),
            "repeat_customers":int(repeated),"repeat_rate":rate(repeated,len(ids)),
        })
        for uid in ids:
            b = follow_group.at[uid,"segment"] if uid in follow_group.index else ABSENT
            matrix[a][b] += 1
            if b != ABSENT:
                present += 1
                same += b == a

    return {
        "method":"Fixed calendar lookback; fit baseline log1p/scaler/KMeans once; frozen follow-up assignments.",
        "coverage_start_inclusive":str(coverage_start.date()),
        "observation_end_exclusive":str(observation_end.date()),
        "baseline_cutoff_exclusive":str(baseline_cutoff.date()),
        "followup_cutoff_exclusive":str(followup_cutoff.date()),
        "repeat_end_exclusive":str((baseline_cutoff+pd.Timedelta(days=repeat_horizon_days)).date()),
        "lookback_days":lookback_days,"repeat_horizon_days":repeat_horizon_days,"k":k,"seed":seed,
        "low_margin_threshold_illustrative":float(low_margin_threshold),
        "baseline_customers":len(baseline),"followup_present_baseline_customers":int(present),
        "followup_absent_baseline_customers":len(baseline)-int(present),
        "followup_new_to_lookback_customers":int(len(later.index.difference(baseline.index))),
        "same_segment_present_customers":int(same),"same_segment_rate_among_present":rate(same,present),
        "followup_low_margin_present_customers":int((follow_group["margin"]<low_margin_threshold).sum()),
        "repeat_customers":int(repeats),"repeat_rate":rate(repeats,len(baseline)),
        "segments":segments,"transition_matrix":matrix,"qa":qa,
    }


def write_outputs(report: dict, out: Path, synthetic: bool = False):
    out.mkdir(parents=True, exist_ok=True)
    report = {**report, "synthetic_fixture": bool(synthetic)}
    (out/"rfm_time_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (out/"segment_summary.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(report["segments"][0]),lineterminator="\n")
        writer.writeheader(); writer.writerows(report["segments"])
    columns=list(next(iter(report["transition_matrix"].values())))
    with (out/"transitions.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["baseline_segment",*columns])
        for a,row in report["transition_matrix"].items(): writer.writerow([a,*[row[b] for b in columns]])
    (out/"rfm_time_audit.html").write_text(report_html(report,synthetic),encoding="utf-8")


def report_html(r: dict, synthetic: bool = False) -> str:
    e=lambda v:html.escape(str(v),quote=True)
    pct=lambda v:"—" if v is None else f"{v*100:.1f}%"
    def table(headers, rows):
        return "<div class='scroll'><table><thead><tr>"+"".join(f"<th>{e(h)}</th>" for h in headers)+"</tr></thead><tbody>"+"".join("<tr>"+"".join(f"<td>{e(v)}</td>" for v in row)+"</tr>" for row in rows)+"</tbody></table></div>"
    seg=table(["Segment","Customers","Mean R (days)","Distinct invoices","Gross spend","Low margin","Repeat rate"],[
        [s["segment"],s["customers"],f"{s['mean_recency_days']:.1f}",f"{s['mean_distinct_invoices']:.1f}",
         f"{s['mean_gross_spend']:.2f}",s["low_margin_customers"],pct(s["repeat_rate"])] for s in r["segments"]])
    cols=list(next(iter(r["transition_matrix"].values())))
    tr=table(["Baseline → Follow-up",*cols],[[a,*[row[b] for b in cols]] for a,row in r["transition_matrix"].items()])
    cards="".join(f"<article><span>{e(label)}</span><strong>{e(value)}</strong></article>" for label,value in [
        ("Baseline customers",r["baseline_customers"]),("Repeat in horizon",pct(r["repeat_rate"])),
        ("Same segment · present only",pct(r["same_segment_rate_among_present"])),
        ("Absent from later lookback",r["followup_absent_baseline_customers"])])
    tag="Synthetic fixture · no real customers" if synthetic else "Local invoice audit · aggregate output"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RFM · Temporal validation</title><style>
:root{{--bg:#f1f4f8;--ink:#172c3c;--mut:#526674;--line:#dbe4e9;--accent:#096870}}*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,sans-serif}}main{{max-width:1080px;margin:auto;padding:30px 22px}}
h1,h2,p{{margin:0}}h1{{font-size:clamp(26px,4vw,38px);line-height:1.15;letter-spacing:-1.3px}}h2{{font-size:20px}}
.hero{{background:#164d57;color:white;border-radius:16px;padding:27px 30px;margin:14px 0 16px}}.hero p{{margin-top:8px;color:#d4e8ed}}
.label{{font-size:11px;letter-spacing:1.5px;text-transform:uppercase;font-weight:700}}.cards{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}}
article,section{{background:white;border:1px solid var(--line);border-radius:13px;padding:18px}}article span{{font-size:13px;color:var(--mut);font-weight:600}}article strong{{display:block;font-size:28px;color:var(--accent)}}
section{{margin:16px 0}}section p{{margin:7px 0;color:var(--mut)}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:13px;min-width:500px}}td,th{{padding:10px 9px;text-align:left;border-bottom:1px solid var(--line)}}th{{background:#f4f7f9;color:var(--mut)}}
.note{{background:#e6f2f1;padding:12px 15px;border-left:4px solid var(--accent)}}footer{{font-size:13px;color:var(--mut);margin:20px 0}}
@media(max-width:650px){{main{{padding:14px 12px}}.hero{{padding:20px}}.cards{{grid-template-columns:1fr 1fr}}section{{padding:14px}}}}
@media print{{body{{background:white}}main{{padding:0}}section{{break-inside:avoid}}}}
</style></head><body><main><div class="label">RFM customer segmentation · temporal QA</div><div class="hero"><div class="label">{e(tag)}</div><h1>Do fitted customer profiles carry forward?</h1><p>Freeze the baseline model, test mature future behavior and show who leaves the later observation window.</p></div>
<div class="cards">{cards}</div><section><h2>Temporal definition</h2><p>Baseline cutoff {e(r['baseline_cutoff_exclusive'])}; follow-up cutoff {e(r['followup_cutoff_exclusive'])}. Fixed {r['lookback_days']}-day lookback, {r['repeat_horizon_days']}-day repeat horizon to {e(r['repeat_end_exclusive'])} (exclusive); verified coverage from {e(r['coverage_start_inclusive'])} to {e(r['observation_end_exclusive'])} (exclusive).</p>
<p class="note">Scaler and K-means fit on baseline purchases strictly before cutoff. Future outcomes never enter baseline fit. The geometric margin is a spacing diagnostic, not a probability.</p></section>
<section><h2>Baseline segment profiles and subsequent observed repeat orders</h2>{seg}<p>Repeat means a new qualifying invoice first observed within the declared future horizon. No randomized intervention or uplift estimate.</p></section>
<section><h2>Frozen model transition matrix</h2>{tr}<p>All baseline customers appear exactly once. {r['followup_new_to_lookback_customers']} later-lookback customers were outside the baseline lookback and are excluded from cohort transition rates.</p></section>
<footer>Illustrative/customer-privacy-aware aggregate audit. Small cells may still disclose information; review suppression before sharing. No customer-level output, causal campaign claim or production validation. Gross spend does not subtract returns.</footer></main></body></html>"""


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    for arg in ("coverage-start","baseline-cutoff","followup-cutoff","observation-end"):
        p.add_argument("--"+arg,required=True)
    p.add_argument("--lookback-days",type=int,default=90)
    p.add_argument("--repeat-horizon-days",type=int,default=30)
    p.add_argument("--k",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--synthetic",action="store_true")
    args=p.parse_args(argv)
    try:
        df=pd.read_csv(args.csv,dtype={"CustomerID":"string","InvoiceNo":"string"})
        report=run_audit(df,coverage_start=args.coverage_start,baseline_cutoff=args.baseline_cutoff,
            followup_cutoff=args.followup_cutoff,observation_end=args.observation_end,
            lookback_days=args.lookback_days,repeat_horizon_days=args.repeat_horizon_days,k=args.k,seed=args.seed)
        write_outputs(report,args.out,args.synthetic)
    except (ValueError,TypeError,OSError) as exc:
        print("Audit could not complete: "+str(exc),file=sys.stderr)
        return 2
    print("Wrote aggregate segment, transition, JSON and local HTML reports.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
