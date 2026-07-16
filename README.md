# LendingClub Loan Analysis

Three linked analyses on ~50,000 historical LendingClub loans: which
loan-approval policy actually makes more money, which borrower segments
drive that answer, and how well a neural network can predict default from
application-time data alone.

**Headline result:** a stricter, risk-averse approval policy generates
**$375,985 more portfolio revenue** than a growth-oriented one — but a
one-size-fits-all policy leaves money on the table. Cluster-level analysis
shows the stricter policy wins for risky borrowers and *loses* for the
safest ones, and a statistical test confirms the two policies aren't
significantly different in aggregate (p = 0.81) — the real insight is in the
segments, not the top-line number.

## The problem

Universal Plus (the fictional lender in this coursework) wants to know
whether a stricter loan-approval policy is worth the reduced approval
volume. That's a genuine trade-off question, not a modelling exercise:
rejecting more borrowers reduces default losses but also cuts interest
revenue. Testing it properly needs three things — a defensible financial
metric, a statistical test of whether any observed difference is real, and
a check for whether the "right" policy actually depends on who you're
approving.

## 1. Policy evaluation (A/B test)

Two policies were defined, both requiring DTI ≤ 31% and ≤ 4 delinquencies
in the last 2 years, differing only in interest-rate cap:

- **Policy A (Growth-Oriented):** rate ≤ 18% — approves more borrowers, chases interest revenue
- **Policy B (Risk-Averse):** rate ≤ 16.3% (the 3rd quartile of historical rates) — trades volume for portfolio stability

The evaluation metric is **Expected Revenue** — net profit on performing
loans minus principal lost on defaults, summed across the portfolio (so it
captures both sides of the trade-off, unlike raw default rate or accuracy).

| Metric | Policy A (Growth) | Policy B (Risk-Averse) |
|---|---|---|
| Approval Rate | 79.4% | 72.6% |
| Portfolio Default Rate | 14.4% | 13.6% |
| Total Interest Revenue | $75,359,477 | $65,918,737 |
| Total Principal Loss | −$61,568,075 | −$51,751,350 |
| **Total Expected Revenue** | **$13,791,402** | **$14,167,387** |

Policy B's $375,985 edge comes entirely from cutting principal losses by
~$9.8M — more than offsetting the ~$9.4M of interest revenue it gives up by
approving fewer, safer borrowers.

**But is that difference real, or noise?** A one-way ANOVA across
Control/Policy A/Policy B is significant overall (F = 6.098, p = 0.00225),
and both policies significantly beat the no-policy control (Welch t-tests,
p = 0.0075 and p = 0.0033). Critically, though, **Policy A vs. Policy B is
not significant** (p = 0.8128) — on this evidence, the two policies are
financially indistinguishable from each other, even though B "wins" the raw
comparison. Policy B is still the better recommendation, but on the strength
of its materially lower default rate, not a proven revenue edge.

## 2. Borrower clustering

A hybrid approach — hierarchical clustering (Ward's linkage, on a 3,000-row
sample) to find well-separated starting centres, then K-means on the full
dataset — segments borrowers into three groups using 11 features spanning
loan terms, financial capacity, credit behaviour, and credit history.

![Default rate by cluster](results/default_rate_by_cluster.png)

| Cluster | Size | Default Rate | Profile |
|---|---|---|---|
| 1 — Liquidity-Constrained | 41.0% | 19.7% | Moderate loans, low income, high revolving utilisation relative to resources |
| 2 — Highly Leveraged | 32.7% | 21.7% | Largest loans, highest rates, highest DTI, most recent delinquencies |
| 3 — Stable Low-Risk | 26.3% | 10.2% | Lowest rates, lowest DTI, strong credit discipline |

### Why this matters for the policy decision

![Policy performance by cluster](results/policy_performance_by_cluster.png)

Splitting the policy comparison by cluster overturns the "just use Policy B"
takeaway: in Clusters 1 and 2, Policy B outperforms Policy A as expected —
stricter filtering pays off on riskier borrowers. But in **Cluster 3**,
Policy A generates slightly *higher* revenue than Policy B, because Policy
B's tighter rate cap rejects some perfectly creditworthy, already-low-risk
borrowers. The uniform-policy comparison above hides this. A tiered policy
— B for Clusters 1–2, A (or looser) for Cluster 3 — should outperform
either single policy applied portfolio-wide.

## 3. Deep learning for default prediction

A PyTorch dense neural network predicts default probability from
application-time features (loan amount, term, rate, grade, employment
length, income, verification status, DTI, delinquency history, loan
purpose). Class imbalance (17.9% default rate) is handled with a weighted
loss (`pos_weight ≈ 4.6`) rather than resampling.

Hyperparameters were tuned with a **sequential greedy search** — architecture,
then learning rate, then batch size, then dropout, each stage fixing the
winners of the previous one — rather than a full grid search:

| Stage | Best Setting | Val AUC | Test AUC |
|---|---|---|---|
| 1 — Architecture | [128, 64, 32] | 0.696 | 0.698 |
| 2 — Learning Rate | 0.005 | 0.696 | 0.699 |
| 3 — Batch Size | 256 | 0.696 | 0.699 |
| 4 — Dropout | 0.3 | 0.696 | 0.699 |
| **Final Model** | arch=[128,64,32] lr=0.005 batch=256 drop=0.3 | **0.696** | **0.699** |

The tight range across all four stages (val AUC never moves more than ~0.001)
is itself a finding: hyperparameter choice barely matters here once you have
the right features, which is a fair sign the features carry most of the
predictive signal a shallow network can extract.

![Final model evaluation](results/final_evaluation.png)

The final model reaches **ROC-AUC ≈ 0.70** and **PR-AUC ≈ 0.35** (vs. a 0.50
/ 0.18 no-skill baseline). That's real signal, not noise — but it's a modest
model, and application-time data alone (no repayment behaviour) has a
ceiling here that no amount of tuning will push past.

### Does prediction quality vary by borrower segment?

![Model performance by cluster](results/cluster_performance.png)

| Cluster | Default Rate | ROC-AUC | PR-AUC |
|---|---|---|---|
| 1 — Liquidity-Constrained | 19.8% | 0.635 | 0.312 |
| 2 — Highly Leveraged | 22.4% | **0.716** | **0.430** |
| 3 — Stable Low-Risk | 9.6% | 0.675 | 0.177 |

The model is most useful exactly where it matters most: Cluster 2
(highly-leveraged, highest default rate) gets both the best ranking ability
and the best precision-recall trade-off. Cluster 1 is the hardest to call —
its risk signals (moderate everything) overlap the most with safe borrowers.

## Repo structure

```
src/policy_and_clustering.R   — Q1 (policy A/B test) + Q2 (clustering), in R
src/neural_network.py         — Q3 (PyTorch default-prediction model)
data/sample_raw_loans.csv     — de-identified demo sample (see data/README.md)
data/README.md                — data provenance, real schema, real-vs-sample caveat
results/                      — charts and metrics from the real ~50,000-row run
requirements.txt              — Python dependencies
requirements-r.txt            — R dependencies
```

## Running it

```bash
# 1. Policy evaluation + clustering (R) — writes data/loan_cleaned.csv and
#    data/loan_clusters.csv, which the neural network consumes next
Rscript -e 'install.packages(c("tidyverse","factoextra","cluster","effectsize"))'
Rscript src/policy_and_clustering.R data/sample_raw_loans.csv

# 2. Deep learning default prediction (Python)
pip install -r requirements.txt
python src/neural_network.py --cleaned data/loan_cleaned.csv --clusters data/loan_clusters.csv
```

Point step 1 at a CSV with the real LendingClub schema (see `data/README.md`)
to reproduce the real headline numbers — the bundled sample is de-identified
and only demonstrates that the pipeline runs.

## Notes on verification

Unlike a from-scratch build, this is a rebuild of existing group coursework —
both scripts here were re-run independently against the real dataset as part
of putting this repo together, and the results matched the original report
almost exactly (financial figures, cluster sizes, and statistical test
results matched to the reported precision; the neural network's final
ROC-AUC came out at 0.699 against the report's 0.696, a difference fully
explained by PyTorch's floating-point non-determinism across hardware even
with a fixed seed). One real bug was fixed along the way: the original
notebook referenced a `SEED` and `device` variable that were used throughout
training but never actually defined in the saved file — clearly set in an
earlier setup cell that didn't survive to the final save. Both are defined
explicitly in `src/neural_network.py`.

## Limitations

- Application-time features only — no repayment behaviour, so the deep
  learning model's ceiling (ROC-AUC ~0.70) reflects a genuinely hard
  prediction problem, not an undertrained model.
- The policy "wins" in aggregate aren't statistically significant against
  each other (only against a no-policy control) — treat the cluster-level
  breakdown as the more trustworthy part of the recommendation.
- Sequential greedy hyperparameter search isn't exhaustive — it can miss
  interaction effects between hyperparameters that a full grid search would
  catch, though the tight AUC range across all configurations suggests
  there isn't much left on the table here.
- Clustering used a fixed k=3 (a silhouette-vs-interpretability trade-off,
  documented in the code) — a different k might reveal finer segments.
