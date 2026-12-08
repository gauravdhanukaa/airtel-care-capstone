# Airtel Care and Retention Desk
Part A
## Part A — Data ingestion, auditing, and cleaning

Part A prepares the subscriber, support-ticket, and monthly-usage data for later
analysis. The workflow is offline and repeatable: the ticket API is simulated,
cleaned tables and audit reports are written to the repository, and the
subscriber-cleaning output is checked for reproducibility.

### Files used and produced

**Main scripts**

- `generate_data.py` creates the synthetic project data.
- `part_a_ingest.py` implements paginated ticket retrieval and retry behavior.
- `part_a_clean.py` audits and cleans subscribers, tickets, and usage data.
- `schema_check.py` defines the reusable schema and record-validation rules.
- `mock_api.py` provides the offline ticket API used by the ingestion workflow.

**Key inputs**

- `data/raw_subscribers.csv`
- `data/plans.csv`
- `data/monthly_usage.csv`
- Ticket records returned by `MockTicketAPI` in `mock_api.py`

**Key outputs**

- Clean tables: `data/clean/subscribers.csv`, `data/clean/tickets.csv`, and
  `data/clean/monthly_usage.csv`
- Audit and validation evidence: `outputs/audit_report.csv` and
  `outputs/validation_report.csv`
- Cleaning and rejection evidence: `outputs/clean_log.json` and
  `outputs/rejected_rows.csv`
- Imputation experiment: `outputs/imputation_experiment.csv`
- Ticket-fetch metrics: `outputs/ingest_report.json`

## A-1 — Subscriber audit and cleaning

### What was done

1. **Audited the raw subscriber export.** The pipeline reads values as strings
   first so the audit can report the source data as supplied, before cleanup.
   It records row counts, exact and repeated-key duplicates, missing values,
   invalid ranges, inconsistent billing totals, unparseable dates, and unknown
   plan IDs in `outputs/audit_report.csv`.
2. **Validated the raw records.** `schema_check.py` checks records against the
   project schema. Raw and cleaned validation issue counts are written to
   `outputs/validation_report.csv`.
3. **Normalized fields and resolved duplicate records.** Text whitespace is
   normalized, names and cities are title-cased, phone numbers are reduced to
   digits, and contract labels are standardized. Exact duplicate rows are
   removed; for repeated subscriber IDs, the latest record is retained.
4. **Rejected unusable subscriber records.** Records with missing or unknown
   plan IDs are excluded and their reasons are recorded in
   `outputs/rejected_rows.csv`.
5. **Repaired numeric fields and retained quality flags.** Invalid or missing
   tenure and monthly charges are imputed; missing support-call counts are
   imputed. The output includes boolean imputation indicators. Billing
   inconsistencies and invalid signup dates are flagged instead of being
   silently discarded.
6. **Cleaned the related datasets.** Tickets are retrieved using the local
   mock API, deduplicated by ticket ID, and rows for rejected subscribers are
   excluded. Monthly-usage rows for rejected subscribers are also excluded.
   Rejected ticket and usage records are included in the rejection report.
7. **Checked repeatability.** The subscriber-cleaning step is run twice and
   the resulting subscriber CSV SHA-256 hashes are recorded in
   `outputs/clean_log.json`.

### Audit findings and modeling risks

The raw subscriber export has **2,450 rows**. Three issues could distort churn
analysis if the data were used without cleaning:

1. **Duplicate subscribers can distort weighting and evaluation.** There are
   **30 exact duplicate rows** and **20 additional repeated subscriber keys**
   after exact duplicates are removed. Leaving these rows in could give some
   subscribers more influence than others and could place the same subscriber
   in both training and evaluation data.
2. **Missing and invalid numeric predictors can bias model inputs.** The audit
   finds **90 missing tenure values**, **60 missing monthly-charge values**,
   and **25 missing support-call counts**. It also finds **6 out-of-range
   tenure values** and **8 non-positive monthly charges**. Treating these
   values as valid, or dropping all affected records, can distort feature
   distributions or remove a non-random subset of subscribers.
3. **Inconsistent billing and source categories can create misleading
   features.** **90 rows** have a total-billed value inconsistent with
   tenure multiplied by monthly charges. The raw export also contains **13
   distinct contract values** and **32 distinct city values**, indicating
   inconsistent category formatting or unexpected labels. These issues can
   fragment categorical features and undermine billing-derived measures.

Other quality issues found include **18 unparseable signup dates** and **7
unknown plan IDs**. The clean pipeline preserves explicit flags for billing
mismatches and invalid dates, and rejects subscribers with missing or unknown
plans rather than assigning a potentially incorrect plan.

### A-1 output checks

| Check | Result |
|---|---:|
| Clean subscribers | 2,388 |
| Clean tickets | 3,568 |
| Open tickets in the clean ticket output | 76 |
| Clean monthly-usage rows | 14,328 |
| Rejected subscribers | 12 |
| Rejected tickets | 14 |
| Rejected usage rows | 72 |
| Clean subscriber validation violations | 0 |

The cleaning log also records **96 tenure imputations**, **68 monthly-charge
imputations**, **25 support-call imputations**, **70 billing-mismatch flags**,
and **18 invalid-signup-date flags**. The imputation counts include values
made unusable by validation, not only blank source cells.

The ticket ingestion report records **3,594 rows fetched**, **3,582 unique
tickets**, and **12 duplicate tickets removed**. It also captures simulated
API behavior (including rate limits and a timeout) without making network
requests.

## A-2 — Imputation experiment and decision

### Experiment

To compare monthly-charge imputation strategies, the pipeline selects **200
known, non-imputed monthly-charge values** using a fixed random seed
(`random.Random(7)`). Each selected value is hidden in turn, the candidate
strategy is estimated from the remaining known values, and mean absolute
error (MAE) is calculated against the hidden values. Results are saved in
`outputs/imputation_experiment.csv`.

| Strategy | MAE (INR) |
|---|---:|
| Global mean | 194.38 |
| Global median | 187.15 |
| Median by plan | 50.25 |

### Decision and trade-offs

The **median monthly charge by plan** performs best in this experiment, with
an MAE of **INR 50.25**, compared with **INR 187.15** for the global median
and **INR 194.38** for the global mean. This supports using a plan-specific
median for missing or invalid monthly charges: subscribers on different plans
can have substantially different typical charges, and grouping by plan
preserves that distinction better than one overall value.

The trade-off is that plan-based imputation depends on a valid plan ID and
sufficient observed charges within each plan. In this dataset, subscribers
with missing or unknown plan IDs are rejected, and known plan groups provide
the basis for the comparison. The experiment evaluates charge imputation
only; it does not establish that the imputed values improve churn-model
performance. It also uses a synthetic dataset and a fixed 200-row holdout, so
the MAE values describe this project data rather than production accuracy.

For the other numeric fields, the current cleaning pipeline uses the overall
median of valid subscriber values for tenure and support calls. Their
imputation strategy is not compared in the A-2 experiment.

## Re-running Part A

From the repository root, install the pinned dependencies and run:

```powershell
python -m pip install -r requirements.txt
python generate_data.py
python part_a_clean.py
```

`part_a_clean.py` writes the cleaned tables and reports listed above. The
ticket API is mocked, so this workflow does not require credentials or an
external service.
