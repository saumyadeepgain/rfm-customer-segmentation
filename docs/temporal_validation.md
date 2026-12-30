# Does an RFM profile carry forward? A temporal audit

**Reproducible synthetic case, not a re-analysis of the UCI workbook.** The existing descriptive K-means analysis holds out customers randomly and measures silhouette. It explicitly notes that future behavior still needs time-based validation. This optional add-on answers a different question: if a product team freezes customer segments at a known cutoff, what is their observed subsequent repeat behavior, and how do the same customers move under the frozen segmentation model?

The original RFM pipeline, notebooks, UCI sample figures, requirements and application remain unchanged. The extra audit is designed as a separate script and uses the existing requirements-core environment.

## Method

1. **Source coverage and cutoffs.** The operator specifies known complete coverage `[coverage_start, observation_end)` in one consistent timezone-naive source calendar. Coverage is not inferred from the largest timestamp. Use half-open, midnight calendar cutoffs. The baseline feature window is exactly `[baseline_cutoff - lookback_days, baseline_cutoff)`; the later feature window is identically defined relative to follow-up. Both must be covered.
2. **Qualifying invoice lines.** Keep valid customer/invoice IDs, positive finite quantities and prices, valid dates and finite gross values; exclude cancelled invoices whose identifier begins with C. Count distinct invoices, gross qualifying line spend without subtracting returns, and calendar days since the last qualifying line. Exact duplicate source lines are not deduped because no unique line identifier is supplied; validate ingestion separately.
3. **Baseline-only fit.** Use log1p, StandardScaler and a specified k-means model (seed 42, n_init=10 by default). Fit all of these on the baseline snapshot only, with no future purchase information. Canonical report labels sort the baseline centroid recency ascending, then frequency and monetary descending; they are identifiers, not verified customer personas.
4. **Mature future outcome.** For the same baseline customers, observed repeat is a qualifying customer+invoice ID whose **first observed qualifying line within covered data** falls in `[baseline_cutoff, baseline_cutoff + repeat_horizon)`. An old invoice continuing after the cutoff does not qualify. The audit rejects an incomplete outcome horizon. Customers outside the baseline cohort are never in its repeat denominator.
5. **Frozen transition matrix.** Transform later known customers with the frozen baseline scaler/model. Do not refit centroids. Include every baseline customer exactly once in a transition row, explicitly marking those with no qualifying later-lookback purchases as **Not in follow-up lookback**, not a segment or churn diagnosis. Track later-lookback entrants outside the baseline separately. Same-segment rate is conditional on presence in follow-up and reports that denominator.
6. **Geometric margin diagnostic.** For a customer, let d1 and d2 be their closest and second-closest Euclidean distances to baseline centroids in the log-transformed standardized feature space. Margin is `(d2-d1)/d2` when d2 > 0, otherwise 0. Mark values below an illustrative 0.15 threshold for review. This is **not calibrated confidence**, nor a probability of retention or correct segmentation.

This deliberately uses a fixed k, enabling a comparison across snapshots. It is not a new silhouette/K-selection study or an out-of-sample customer prediction benchmark; repeat outcomes are associations in the same baseline cohort, not prospective predictive accuracy.

## Run the synthetic demo

Use Python 3.11/3.12 from the repository root:

```sh
python -m pip install -r requirements-core.txt
python -m unittest test_rfm_time_audit -v
python -m qa.rfm_time_audit qa/synthetic_rfm.csv --coverage-start 2026-01-01 --baseline-cutoff 2026-04-01 --followup-cutoff 2026-07-01 --observation-end 2026-07-01 --lookback-days 90 --repeat-horizon-days 30 --synthetic --out qa/example_output
```

Open [the aggregate HTML report](../qa/example_output/rfm_time_audit.html), [JSON evidence](../qa/example_output/rfm_time_audit.json), [segment summary](../qa/example_output/segment_summary.csv) and [transition matrix](../qa/example_output/transitions.csv). The fixture is deterministic, contains 101 fictional invoice rows, and the output contains no customer identifiers.

| Synthetic result | Value |
| --- | ---: |
| Mature 90-day baseline customers | 20 |
| New distinct qualifying invoice in next 30 days | 9 of 20 (45%) |
| Baseline customers with a purchase in follow-up lookback | 11 |
| Same frozen segment among the 11 present | 3 (27.3%) |
| Baseline customers not present later | 9 |
| Later-lookback customers outside baseline | 3 |

The two fitted baseline segments in this synthetic example happened to contain 10 customers each, with observed 30-day repeat of 7/10 and 2/10. Their deliberately constructed histories produce those differences; no empirical customer or campaign claim follows from them.

The temporal transition matrix:

| Baseline group | Later Segment 1 | Later Segment 2 | Not in follow-up lookback |
| --- | ---: | ---: | ---: |
| Segment 1 | 0 | 8 | 2 |
| Segment 2 | 0 | 3 | 7 |

This synthetic pattern illustrates why later absence and within-cohort movement need explicit reporting. Segment drift can reflect changing recency, spending, incomplete data, a changed acquisition mix, or genuine behavior; no cause is identified here.

## Authorized local input

CSV columns: `CustomerID,InvoiceNo,InvoiceDate,Quantity,UnitPrice`. The CLI reads customer/invoice IDs as strings and only exports aggregate summary rows, transition counts and metadata. Use source-local timezone-naive invoice timestamps. Only qualifying positive lines and invoices first observed within declared coverage contribute. Use appropriate independent input coverage validation. Do not put raw or identifiable invoices into Git. The CLI limits inputs to one million rows.

Do not use customer-level data for public previews. Even aggregates can disclose small cells; apply your organization's disclosure thresholds before sharing. The internal snapshot DataFrame is local analytics data, not a publishable artifact.

## Evidence and limits

The included tests check cutoff and lookback boundaries, future append invariance, duplicate invoice-line handling, invalid/cancelled values, mature outcome coverage, continuation-vs-new order semantics, frozen assignments, deterministic input-order behavior, transition reconciliation, geometric margin bounds and aggregate-only output. See [12 new passing tests](../qa/example_output/TEST_RESULTS.txt) and [the 2 original metric tests](../qa/example_output/BASE_TEST_RESULTS.txt), run against unchanged base files from commit d6e49eef4eb8ae174824659c46cf4ffef8f81a23 (no real dataset).

No UCI data was downloaded or rerun for the add-on. No real customers, retention improvements, revenue benefits, or statistically significant campaign effects are asserted. Gross spend excludes returns; first observed invoice is limited by source coverage. The same-customer temporal audit does not identify incremental causality or replace a randomized campaign holdout, and the synthetic fixture is not external validation.
