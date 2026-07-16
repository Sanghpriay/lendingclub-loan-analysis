# About the data

`sample_raw_loans.csv` is a **de-identified demo sample** (500 rows), built by
independently shuffling each column of the real dataset and replacing the two
free-text fields (`emp_title`, `desc`) with generic placeholders. This breaks
any real row's data from staying together, so it does not reproduce any real
borrower's record, while keeping the column schema and each column's
marginal distribution realistic enough that the pipeline runs meaningfully
end-to-end. Results from this sample are **not** the headline numbers — see
the main README for those.

## Why the real data isn't here

The real dataset (~50,000 LendingClub loans, early 2012–2013 vintage, with
finalised outcomes) was provided directly for this university assignment.
It wasn't sourced from a public dataset, and coursework-provided data isn't
necessarily cleared for public redistribution even in a form that's already
free of direct identifiers — so it's kept out to be safe.

## Real dataset schema (for reference)

The raw file has 57 columns (standard LendingClub loan-level fields —
`loan_amnt`, `int_rate`, `grade`, `annual_inc`, `dti`, `delinq_2yrs`,
`loan_status`, `loan_is_bad`, etc.). `src/policy_and_clustering.R` narrows
this down to the ~14 columns actually used for policy evaluation and
clustering, and writes two intermediate files that `src/neural_network.py`
consumes:

| File | Contents |
|---|---|
| `data/loan_cleaned.csv` | One row per loan: core features, `Expected_Rev`, and each policy's accept/reject decision |
| `data/loan_clusters.csv` | `id`, `cluster` — the K-means segment each borrower was assigned to |

All headline results in the main README were produced by running both
scripts against the real ~50,000-row dataset.
