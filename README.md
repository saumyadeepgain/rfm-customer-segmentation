# Customer segmentation with RFM and K-means

[**Explore the two customer profiles**](https://saumyadeep-gain.onrender.com/rfm.html) · [60-day repeat purchase analysis](https://saumyadeep-gain.onrender.com/retention.html) · [Standalone modelling code](https://github.com/saumyadeepgain/feature-prioritization-engine/tree/main/studies/retention)

The UK retail segmentation describes past purchases. The Olist analysis tests repeat-order prediction at a later cutoff. OfferLab evaluates email policy on a separate randomized dataset. Each page keeps its own population and outcome definition.

**Which customers are worth inviting back?** On the UCI Online Retail workbook, a two-group model separates frequent recent buyers from a larger group that has gone much longer between orders.

[Run the analysis](#reproduce-the-analysis) · [Python pipeline](rfm_segmentation.py) · [Cluster selection](docs/silhouette_scores.png) · [Exploratory notebook](RFM_Segmentation.ipynb)

![Standardized recency, frequency and monetary value by customer group](docs/snake_plot.png)

## OfferLab · Should we send an email?

[Try OfferLab in your browser](https://saumyadeep-gain.onrender.com/offerlab.html) · [Open the interactive case study](offerlab/README.md) · [Downloadable offline dashboard](offerlab/OfferLab.html) · [Read the decision memo](offerlab/DECISION.md)

Customer segments suggest who might buy. A separate randomized experiment measures what changes because of a campaign. OfferLab uses 32,000 customers to choose one of three actions for each segment, then evaluates that rule on another 32,000. Change margin and contact cost to see when the choice changes. The direct comparison with a fixed campaign includes uncertainty.

## Customer profiles

| Profile | Customers | Days since last purchase | Distinct invoices | Gross spend |
| --- | ---: | ---: | ---: | ---: |
| Recent, frequent buyers | 1,669 | 26.4 | 8.4 | £4,544.40 |
| Less frequent buyers | 2,669 | 134.7 | 1.7 | £497.10 |

Metrics are customer means rounded to one decimal. The profile names describe the fitted groups. Numeric cluster labels can change between runs.

**Next decision.** Within the second group, separate one-time customers from previously frequent buyers. Test a reminder against a randomized holdout, using 30-day repeat orders and incremental gross margin. Historical clusters alone cannot measure the effect of a campaign.

## From invoices to segments

1. Read 541,909 transaction lines. Keep 397,884 positive-price, positive-quantity lines with identifiable customers and valid orders. Exclude cancellations. Gross spend sums qualifying lines without subtracting returns.
2. For each of 4,338 customers, count **distinct invoices**, sum quantity × unit price and measure calendar days since the last purchase as of the day after the dataset ends.
3. Reserve 20% of customers. Apply `log1p`, fit scaling on the training group and compare 2–10 clusters by silhouette score.
4. With seed 42, two clusters scored **0.4325 on training customers and 0.4332 on 868 held-out customers**. These measure separation within this dataset. Future behavior requires a time-based validation.
5. Refit on all customers to produce the profiles above. Inspect the [distributions](docs/rfm_boxplots.png) before using averages to design an offer.

## Reproduce the analysis

Use Python 3.11 or 3.12 from the repository root. The download step retrieves [Online Retail from UCI](https://archive.ics.uci.edu/dataset/352/online+retail). The raw workbook and customer-level data stay local.

```bash
python -m pip install -r requirements-core.txt
python -m unittest -v
python download_data.py
python rfm_segmentation.py
```

The script writes the profile table, model-selection curves and plots to `output/`. Results above use pandas 2.2.3 and scikit-learn 1.8.0. The [broader notebook study](RFM_Customer_Segmentation_Master.ipynb) includes additional models and uses [the full dependencies](requirements.txt). Its preprocessing and grouping choices can differ from this script.



## Optional: validate segments through time

The [temporal RFM audit](docs/temporal_validation.md) fits log scaling and K-means strictly before a historical cutoff, uses mature subsequent repeat-order outcomes, and reports transitions under the same frozen model, including baseline customers absent from the later lookback. The small synthetic case demonstrates cutoff guards, repeat semantics and the nearest-centroid margin diagnostic—not calibrated confidence or measured campaign lift. The original UCI customer profile metrics are unchanged.

The three analyses use distinct scopes: UCI Online Retail historical profiles, a fictional temporal-validation fixture, and OfferLab grouped historical randomized-experiment evidence. No raw customer observations are included by these additions, no messages can be sent, and the modeled contributions are not observed profits or present-day campaign performance. See [OfferLab data rights and limitations](offerlab/README.md#reproduce).
