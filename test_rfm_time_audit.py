"""Temporal QA, intentionally independent from existing test_rfm.py."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from qa.rfm_time_audit import (
    ABSENT, REQUIRED, assign_frozen, calendar_cutoff, clean_lines,
    compute_snapshot, fit_baseline, repeat_customer_ids, run_audit, write_outputs,
)

ROOT = Path(__file__).resolve().parent
CONFIG = dict(coverage_start="2026-01-01", baseline_cutoff="2026-04-01",
              followup_cutoff="2026-07-01", observation_end="2026-07-01",
              lookback_days=90, repeat_horizon_days=30, k=2, seed=42)


def frame(rows):
    return pd.DataFrame(rows,columns=REQUIRED)


class TemporalAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture=pd.read_csv(ROOT/"qa/synthetic_rfm.csv",dtype={"CustomerID":"string","InvoiceNo":"string"})

    def test_cutoff_and_lookback_boundaries_include_start_exclude_cutoff(self):
        raw=frame([
            ["a","old","2025-12-31 23:59",1,999],
            ["a","first","2026-01-01 00:00",1,10],
            ["a","next","2026-03-31 23:59",2,3],
            ["a","future","2026-04-01 00:00",1,999],
        ])
        clean,_=clean_lines(raw)
        a=compute_snapshot(clean,"2026-04-01",90).loc["a"]
        self.assertEqual((a.Recency,a.Frequency,a.MonetaryValue),(1,2,16))

    def test_distinct_invoices_multiple_lines_and_no_input_mutation(self):
        raw=frame([
            ["a","one","2026-03-28 09:00",1,4],
            ["a","one","2026-03-28 09:00",3,2],
            ["a","two","2026-03-31 21:00",1,6],
        ])
        before=raw.copy(deep=True)
        clean,_=clean_lines(raw)
        a=compute_snapshot(clean,"2026-04-01",90).loc["a"]
        self.assertEqual((a.Recency,a.Frequency,a.MonetaryValue),(1,2,16))
        pd.testing.assert_frame_equal(raw,before)

    def test_invalid_rows_excluded_and_diagnostics_reconcile(self):
        raw=frame([
            ["a","x","2026-03-01",1,10],
            ["","x","2026-03-01",1,10],
            ["a","cancelled-no","2026-03-01",1,10],
            ["a","y","invalid-date",1,10],
            ["a","negative","2026-03-01",-1,10],
            ["a","zero","2026-03-01",1,0],
            ["a","nan","2026-03-01",1,float("nan")],
            ["a","infinite","2026-03-01",1,float("inf")],
            ["a","overflow","2026-03-01",1e300,1e300],
        ])
        cleaned,q=clean_lines(raw)
        self.assertEqual(len(cleaned),1)
        self.assertEqual(q,dict(input_rows=9,missing_identity_rows=1,cancelled_rows=1,
            invalid_date_rows=1,nonpositive_or_invalid_value_rows=4,invalid_gross_rows=1,qualifying_rows=1))

    def test_invalid_headers_and_timezone_data_rejected(self):
        with self.assertRaises(ValueError): clean_lines(pd.DataFrame({"bad":[]}))
        with self.assertRaises(ValueError): clean_lines(frame([["a","x","2026-03-01T10:00:00+05:30",1,5]]))
        for cutoff in ("2026-04-01T00:00:00Z","2026-04-01 12:00","not-date",0):
            with self.assertRaises(ValueError): calendar_cutoff(cutoff)

    def test_repeat_excludes_old_invoice_continuation_and_horizon_end(self):
        raw=frame([
            ["a","old","2026-03-31 23:59",1,10],
            ["a","old","2026-04-01 01:00",1,10],
            ["b","new","2026-04-01 00:00",1,10],
            ["c","late","2026-05-01 00:00",1,10],
            ["d","last","2026-04-30 23:59",1,10],
            ["e","Creturn","2026-04-02",1,10],
        ])
        clean,_=clean_lines(raw)
        self.assertEqual(repeat_customer_ids(clean,"2026-04-01",30),{"b","d"})

    def test_observation_coverage_and_maturity_guards(self):
        with self.assertRaisesRegex(ValueError,"lookback is incomplete"):
            run_audit(self.fixture,**{**CONFIG,"coverage_start":"2026-01-02"})
        with self.assertRaisesRegex(ValueError,"outcome horizon is not mature"):
            run_audit(self.fixture,**{**CONFIG,"followup_cutoff":"2026-04-02","observation_end":"2026-04-30"})
        with self.assertRaises(ValueError):
            run_audit(self.fixture,**{**CONFIG,"followup_cutoff":"2026-08-01"})
        for arg in ({"lookback_days":0},{"repeat_horizon_days":0},{"k":1},{"seed":-1},
                    {"low_margin_threshold":float("nan")},{"low_margin_threshold":True}):
            with self.assertRaises(ValueError): run_audit(self.fixture,**{**CONFIG,**arg})

    def test_future_input_changes_do_not_change_baseline_fit(self):
        r=run_audit(self.fixture,**CONFIG)
        future=frame([["fixture-01","added-future","2026-04-02",10000,10000],
                      ["new-future","added-future2","2026-06-16",9999,9999]])
        r2=run_audit(pd.concat([self.fixture,future],ignore_index=True),**CONFIG)
        fields=("segment","customers","mean_recency_days","mean_distinct_invoices",
                "mean_gross_spend","median_geometric_margin","low_margin_customers")
        self.assertEqual([{k:s[k] for k in fields} for s in r["segments"]],
                         [{k:s[k] for k in fields} for s in r2["segments"]])

    def test_exact_synthetic_outcomes_and_matrix_cover_baseline(self):
        r=run_audit(self.fixture,**CONFIG)
        self.assertEqual(r["baseline_customers"],20)
        self.assertEqual(r["repeat_customers"],9)
        self.assertEqual(r["repeat_rate"],.45)
        self.assertEqual(r["followup_present_baseline_customers"],11)
        self.assertEqual(r["followup_absent_baseline_customers"],9)
        self.assertEqual(r["followup_new_to_lookback_customers"],3)
        self.assertEqual(r["transition_matrix"],{
            "Segment 1":{"Segment 1":0,"Segment 2":8,ABSENT:2},
            "Segment 2":{"Segment 1":0,"Segment 2":3,ABSENT:7}})
        self.assertEqual(r["same_segment_rate_among_present"],3/11)
        for s in r["segments"]:
            self.assertEqual(sum(r["transition_matrix"][s["segment"]].values()),s["customers"])
            self.assertLessEqual(s["repeat_customers"],s["customers"])

    def test_deterministic_under_reordered_input(self):
        r=run_audit(self.fixture,**CONFIG)
        r2=run_audit(self.fixture.sample(frac=1,random_state=8).reset_index(drop=True),**CONFIG)
        self.assertEqual(r,r2)

    def test_margin_is_bounded_and_frozen_assignments_not_refit(self):
        cleaned,_=clean_lines(self.fixture)
        base=compute_snapshot(cleaned,"2026-04-01",90)
        later=compute_snapshot(cleaned,"2026-07-01",90)
        scaler,model,names=fit_baseline(base,2,42)
        before=model.cluster_centers_.copy(),scaler.mean_.copy(),scaler.scale_.copy()
        for group in (assign_frozen(base,scaler,model,names),assign_frozen(later,scaler,model,names)):
            self.assertTrue(group.margin.between(0,1).all())
        for a,b in zip(before,(model.cluster_centers_,scaler.mean_,scaler.scale_)):
            np.testing.assert_array_equal(a,b)

    def test_poor_baseline_and_empty_later_cohort(self):
        cleaned,_=clean_lines(frame([["a","i","2026-03-01",1,5],["b","j","2026-03-01",1,5]]))
        with self.assertRaises(ValueError):
            fit_baseline(compute_snapshot(cleaned,"2026-04-01",90),2,42)
        subset=self.fixture.loc[self.fixture["InvoiceNo"].str.startswith("A",na=False)
                                & ~self.fixture["CustomerID"].eq("fixture-20")]
        r=run_audit(subset,**CONFIG)
        self.assertEqual(r["followup_present_baseline_customers"],0)
        self.assertIsNone(r["same_segment_rate_among_present"])

    def test_aggregate_output_no_raw_ids_and_strict_json(self):
        r=run_audit(self.fixture,**CONFIG)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            write_outputs(r,out,synthetic=True)
            self.assertEqual({x.name for x in out.iterdir()},
                {"rfm_time_audit.json","rfm_time_audit.html","segment_summary.csv","transitions.csv"})
            for x in out.iterdir(): self.assertNotIn("fixture-",x.read_text(encoding="utf-8"))
            js=json.loads((out/"rfm_time_audit.json").read_text())
            self.assertTrue(js["synthetic_fixture"])
            self.assertIn("not a probability",(out/"rfm_time_audit.html").read_text())


if __name__=="__main__": unittest.main()
