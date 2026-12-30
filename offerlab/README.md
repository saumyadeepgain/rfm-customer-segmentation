# OfferLab

**Should a retailer personalize its next email campaign?** The simpler men's merchandise email has the largest estimated contribution in this historical experiment. The comparison with personalized targeting is too close to declare a winner.

[Try OfferLab in your browser](https://saumyadeep-gain.onrender.com/offerlab.html) · [Download the app from GitHub](OfferLab.html) · [Product decision and pilot](DECISION.md) · [Statistical engine](engine.js) · [Rebuild the evidence](build.py)

On GitHub, select **Download raw file** on the HTML page. Open the saved file in a browser. The dashboard works offline, stores no customer rows and cannot send email. The work was developed with AI assistance.

## Try the decision

1. Start at 40% margin, $0.02 per email and 10,000 eligible customers. Compare the men's merchandise email with the eight-group rule.
2. Increase contact cost. Watch how the learned rule changes who gets contacted. The audience slider scales the projection. It cannot improve the precision of the experiment.
3. Use **Experiment** to check the original counts. Use **Targeting rule** to inspect which groups have a negative result on data the rule never saw.
4. Export a decision brief with the inputs, policy choices, projected sends, adjusted intervals and a direct comparison.

## What the experiment establishes

Kevin Hillstrom's [MineThatData challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) randomly assigned 64,000 prior customers to two merchandise campaigns or no email. The follow-up lasted two weeks. An independently hosted [CSV copy](https://github.com/AdityaDabrase/ab-testing-email-marketing/blob/5866d7e8b50f46239c80d0ffa543fda501939ecc/data/raw/hillstrom.csv) is pinned by revision and validated after line-ending normalization. This study is separate from the UCI Online Retail data in the parent project. No identities are joined between datasets.

| Full randomized arm | Assigned | Visitors | Buyers | Conversion | Spend / assigned |
|---|---:|---:|---:|---:|---:|
| No email | 21,306 | 2,262 | 122 | 0.573% | $0.653 |
| Men's merchandise | 21,307 | 3,894 | 267 | 1.253% | $1.423 |
| Women's merchandise | 21,387 | 3,238 | 189 | 0.884% | $1.077 |

## Model and evaluation

Shuffle rows using Python seed 2026. Train on 32,000 rows and hold out 32,000. Split each half into eight groups using past purchase recency of six months or less, prior spend of at least $200 and the original newbie flag. The two email names refer to merchandise. The policy never uses a recipient's gender or post-email behavior.

For each group, the training rule maximizes estimated spend times gross margin minus send cost across three actions. No email wins ties with either campaign. On holdout data, compute the mean spend difference between the selected action and no email within each group. Weight by that group's share of eligible holdout customers. Subtract one contact cost for each expected send. Always use assigned customers in the denominator.

| Strategy | Net per 10,000 vs no email | Approx. simultaneous 95% interval |
|---|---:|---:|
| Send men's merchandise to all | $2,878 | $595 to $5,161 |
| Send women's merchandise to all | $890 | −$969 to $2,749 |
| Targeted mix | $1,958 | −$159 to $4,075 |

These are hypothetical contributions at the starting assumptions, before fixed costs. They are not observed profits. Comparing the men's email with the mix directly gives **+$920** with an interval **−$171 to +$2,010**. The full-sample table and the holdout estimates answer different questions.

For the contrast between any two policies, groups selecting the same action contribute exactly zero difference and variance. Otherwise add the two independent within-group sample variances divided by their respective arm sizes. Multiply by squared group weight and squared margin, then sum across groups. Use the square root as the standard error. The critical value is 2.63826 for six two-sided pairwise comparisons using Bonferroni at family level 5%.

The calculation conditions on the learned rule, fixed group weights, fixed costs and one choice of settings. Changing sliders and choosing a scenario after looking at its outcome introduces selection risk. The intervals use large-sample approximations and do not capture market drift, acquisition costs or a change in customer mix. Spend is skewed and only 578 people bought. A new test is essential for any current audience.

## Reproduce

Python 3.12 and Node 18+ are sufficient. No package installation is required. Run from the offerlab directory.

~~~sh
python build.py
node check.cjs
~~~

To reproduce from individual observations, either let the builder read the pinned CSV into memory with `python build.py --download` or download the linked CSV separately. Keep the source file outside this repository. With a local copy run the following.

~~~sh
python build.py --csv /path/to/hillstrom.csv
node check.cjs
python crosscheck.py /path/to/hillstrom.csv
~~~

The builder validates the input, saves only 48 cells of counts and sums in [summary.json](summary.json) and assembles the HTML. [The checks](check.cjs) exercise 505 scenarios, all ordered contrasts, holdout isolation, edge cases and interface logic in Node. [The cross-check](crosscheck.py) computes results directly from raw lists with Python's sample variance and compares them with the JavaScript implementation for four scenarios. Browser QA on 30 December 2026 verified the actual offline browser at 1440, 390, and 360 px. All three tabs fit without page-level horizontal overflow; sliders, direct contrast, reset, and the actual decision-brief download passed. Narrow tables keep their own scroll region. The original data, calculations, and interpretation are unchanged.

Optional actual-browser regression (requires Playwright and an installed Chromium): `python browser_qa.py`. Set CHROMIUM_PATH if using a separately installed browser. No network requests or campaign sending.

The original challenge invites sharing analysis findings; no general raw-data redistribution license has been verified. Public evidence is limited to grouped analytical results and code. Keep individual observations out of Git and obtain/use them only under applicable source terms. The offline demo requires no raw download and cannot send email. Historical group-level evidence is not current customer or campaign performance.
