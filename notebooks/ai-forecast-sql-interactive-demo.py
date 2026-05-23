# Databricks notebook source
# MAGIC %md
# MAGIC # ai_forecast() — Time Series Forecasting in SQL — Interactive Demo
# MAGIC
# MAGIC | | |
# MAGIC |---|---|
# MAGIC | **Feature Stage** | GA |
# MAGIC | **Documentation** | [Databricks Docs](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_forecast) |
# MAGIC | **Domain** | Financial Services / Banking |
# MAGIC | **Runtime** | Pro or Serverless SQL warehouse — DBR 14.3+ recommended for the notebook scaffolding |
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## What You'll Learn
# MAGIC
# MAGIC 1. **The core concept** — `ai_forecast()` is a built-in SQL **table-valued function** that turns any aggregated time series into a Prophet-style probabilistic forecast in *one* statement. No model training. No MLflow. No Python.
# MAGIC 2. **Practical application** — forecast many independent series (per-MCC, per-region, per-product) and many metrics in a *single* call, persist the result as a Delta table, and join it back to history for capacity planning.
# MAGIC 3. **Real-world banking scenario** — for a fictional regional bank (*FirstLakehouse Bank*), forecast **next-quarter card-transaction volume** by Merchant Category Code, surface a fraud-baseline recalibration flag, and stitch actuals + forecast into one BI-ready snapshot table.
# MAGIC
# MAGIC ## Prerequisites
# MAGIC
# MAGIC - Databricks workspace with **Unity Catalog** enabled
# MAGIC - **AI functions** enabled at the workspace level (some cross-geo regions are gated)
# MAGIC - For the `ai_forecast()` queries themselves, a **Pro** or **Serverless** SQL warehouse — Classic warehouses are not supported
# MAGIC
# MAGIC > **Getting Started:** Configure your catalog and schema in the widgets below, then click **Run All**.
# MAGIC > The notebook generates its own sample data — no external dependencies needed.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configure: Catalog & Schema Widgets
# MAGIC
# MAGIC The two widgets below let you redirect every table this notebook creates to a catalog and schema you own. Defaults are `lakemeter_catalog.ai_forecast_sql`.

# COMMAND ----------

dbutils.widgets.text("catalog", "lakemeter_catalog", "Catalog")
dbutils.widgets.text("schema", "ai_forecast_sql", "Schema")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
spark.sql(f"USE CATALOG {catalog}")
spark.sql(f"USE SCHEMA {schema}")
print(f"Using: {catalog}.{schema}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 — Generate a Synthetic FSI Banking Data Model
# MAGIC
# MAGIC Before we showcase `ai_forecast()`, we need a realistic dataset to forecast against. This section builds a comprehensive **financial services data model** for a fictional regional bank — *FirstLakehouse Bank* — covering customers, merchant categories, daily card-transaction volume, loans, and compliance reviews.
# MAGIC
# MAGIC ### Tables produced
# MAGIC
# MAGIC | Table | Rows | Grain | Purpose |
# MAGIC | --- | --- | --- | --- |
# MAGIC | `customers` | 500 | one row per account holder | KYC, risk rating, branch/region — used for slicing |
# MAGIC | `merchant_categories` | 8 | one row per MCC | reference dimension for transactions |
# MAGIC | `daily_transactions` | ~5,840 | `(date, mcc_code)` | **primary forecasting target** — daily count + dollar volume across ~2 years |
# MAGIC | `loans` | 300 | one row per loan | portfolio for cross-feature joins |
# MAGIC | `compliance_reviews` | 400 | one row per audit | AML/KYC/SOX audit trail |
# MAGIC
# MAGIC > **Why a long-format daily time series?** `ai_forecast()` consumes rows shaped as `(timestamp, group_key, target_value)` and returns a forecast per group. The `daily_transactions` table embeds the four patterns the forecaster is designed to learn: **weekly seasonality** (weekend lifts on dining/travel), **yearly seasonality** (sinusoidal), a mild **upward trend**, and **holiday bumps** around Black Friday and Christmas.
# MAGIC
# MAGIC ### Design choices
# MAGIC
# MAGIC - **PySpark built-ins only** — no Faker, no `pip install`. Every value is derived from `spark.range`, `F.rand()`, or `F.hash()` so the notebook is reproducible on any SQL Warehouse or serverless cluster.
# MAGIC - **Realistic skew** — most customers are low-risk, transactions skew small with a long tail of large purchases, compliance reviews mostly pass.
# MAGIC - **Stable seeds** — `F.rand(seed)` is used where determinism matters so each run produces the same forecast inputs.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, DoubleType, DateType,
)

# `catalog` and `schema` are already defined from the widget setup in the
# previous part of the notebook. We only build the fully-qualified names here.
customers_table         = f"{catalog}.{schema}.customers"
merchant_cats_table     = f"{catalog}.{schema}.merchant_categories"
daily_txn_table         = f"{catalog}.{schema}.daily_transactions"
loans_table             = f"{catalog}.{schema}.loans"
compliance_table        = f"{catalog}.{schema}.compliance_reviews"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
spark.sql(f"USE CATALOG {catalog}")
spark.sql(f"USE SCHEMA {schema}")

print(f"Writing tables to: {catalog}.{schema}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.1 — `customers` dimension
# MAGIC
# MAGIC The customer table anchors every other dataset in this demo. We generate **500 account holders** spread across three regions, four account types, and a realistic risk-rating distribution.
# MAGIC
# MAGIC | Column | Type | Notes |
# MAGIC | --- | --- | --- |
# MAGIC | `customer_id` | string | `CUST_000001` … `CUST_000500` |
# MAGIC | `full_name` | string | synthesized from first/last name pools |
# MAGIC | `ssn_masked` | string | always `***-**-####` — *never* a real SSN |
# MAGIC | `email` | string | `firstname.lastname@example.com` |
# MAGIC | `phone` | string | E.164-style fictional number |
# MAGIC | `account_type` | string | `savings` / `checking` / `credit` / `investment` |
# MAGIC | `branch_code` | string | `BR_001` … `BR_050` |
# MAGIC | `region` | string | `AMER` / `EMEA` / `APAC` |
# MAGIC | `kyc_status` | string | `verified` / `pending` / `expired` |
# MAGIC | `risk_rating` | string | `low` (75%) / `medium` (20%) / `high` (5%) |
# MAGIC | `onboarded_date` | date | uniformly distributed over the last 5 years |
# MAGIC
# MAGIC > **Privacy note:** every identifier is fabricated. The `ssn_masked` column intentionally stores only the masked form so the demo can model PII handling without touching real PII.

# COMMAND ----------

first_names = ["Aiko", "Ben", "Chen", "Diego", "Elena", "Farhan", "Grace", "Hiro",
               "Imani", "Javier", "Kira", "Liam", "Mei", "Noah", "Olu", "Priya",
               "Quinn", "Rosa", "Saanvi", "Tomas", "Uma", "Viktor", "Wren", "Xavi",
               "Yara", "Zane"]
last_names  = ["Adler", "Banks", "Chen", "Dasgupta", "Edwards", "Fontana", "Garcia",
               "Hassan", "Ito", "Jansen", "Kowalski", "Lopez", "Mensah", "Nakamura",
               "Okafor", "Park", "Quincy", "Rivera", "Singh", "Tanaka", "Uchida",
               "Velasquez", "Wright", "Xu", "Yamamoto", "Zhao"]
account_types = ["savings", "checking", "credit", "investment"]
regions       = ["AMER", "EMEA", "APAC"]
kyc_statuses  = ["verified", "pending", "expired"]

first_names_arr   = F.array(*[F.lit(x) for x in first_names])
last_names_arr    = F.array(*[F.lit(x) for x in last_names])
account_types_arr = F.array(*[F.lit(x) for x in account_types])
regions_arr       = F.array(*[F.lit(x) for x in regions])
kyc_arr           = F.array(*[F.lit(x) for x in kyc_statuses])

customers_df = (
    spark.range(1, 501).withColumnRenamed("id", "cust_idx")
    .withColumn("customer_id", F.format_string("CUST_%06d", F.col("cust_idx")))
    .withColumn("first_name",  first_names_arr[F.abs(F.hash("cust_idx")) % len(first_names)])
    .withColumn("last_name",   last_names_arr[F.abs(F.hash(F.col("cust_idx") + F.lit(7))) % len(last_names)])
    .withColumn("full_name",   F.concat_ws(" ", "first_name", "last_name"))
    .withColumn("ssn_masked",
                F.concat(F.lit("***-**-"),
                         F.format_string("%04d", F.abs(F.hash(F.col("cust_idx") + F.lit(13))) % 10000)))
    .withColumn("email",
                F.concat_ws(".", F.lower("first_name"), F.lower("last_name"))
                 .alias("e"))
    .withColumn("email", F.concat(F.col("email"), F.lit("@example.com")))
    .withColumn("phone",
                F.format_string("+1-555-%04d",
                                F.abs(F.hash(F.col("cust_idx") + F.lit(29))) % 10000))
    .withColumn("account_type", account_types_arr[F.abs(F.hash(F.col("cust_idx") + F.lit(31))) % 4])
    .withColumn("branch_code",
                F.format_string("BR_%03d",
                                (F.abs(F.hash(F.col("cust_idx") + F.lit(41))) % 50) + 1))
    .withColumn("region",       regions_arr[F.abs(F.hash(F.col("cust_idx") + F.lit(53))) % 3])
    .withColumn("kyc_status",   kyc_arr[F.abs(F.hash(F.col("cust_idx") + F.lit(61))) % 3])
    .withColumn("risk_roll",    F.rand(seed=42))
    .withColumn("risk_rating",
                F.when(F.col("risk_roll") < 0.75, "low")
                 .when(F.col("risk_roll") < 0.95, "medium")
                 .otherwise("high"))
    .withColumn("days_back",    F.abs(F.hash(F.col("cust_idx") + F.lit(73))) % 1825)  # up to 5 years
    .withColumn("onboarded_date",
                F.date_sub(F.lit("2026-01-01").cast("date"), F.col("days_back")))
    .select(
        "customer_id", "full_name", "ssn_masked", "email", "phone",
        "account_type", "branch_code", "region", "kyc_status",
        "risk_rating", "onboarded_date",
    )
)

(customers_df.write
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(customers_table))

print(f"Wrote {spark.table(customers_table).count()} rows to {customers_table}")
display(spark.table(customers_table).limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.2 — `merchant_categories` reference
# MAGIC
# MAGIC We use **eight common Merchant Category Codes (MCCs)**. Each row carries the parameters that drive the daily-volume simulation in the next step:
# MAGIC
# MAGIC | Column | Meaning |
# MAGIC | --- | --- |
# MAGIC | `mcc_code` | Industry-standard MCC identifier (e.g. `5411` for grocery) |
# MAGIC | `category` | Human-readable name |
# MAGIC | `base_volume` | Average daily transaction count at the category baseline |
# MAGIC | `weekend_lift` | Multiplicative weekend boost (e.g. 1.30 = 30% lift Sat/Sun) |
# MAGIC | `holiday_lift` | Black-Friday/Christmas boost |
# MAGIC | `avg_ticket` | Mean ticket size in USD |
# MAGIC
# MAGIC These values are deliberately distinct so the forecaster's per-group seasonality detection has something to discover.

# COMMAND ----------

categories_schema = StructType([
    StructField("mcc_code",     StringType(),  False),
    StructField("category",     StringType(),  False),
    StructField("base_volume",  IntegerType(), False),
    StructField("weekend_lift", DoubleType(),  False),
    StructField("holiday_lift", DoubleType(),  False),
    StructField("avg_ticket",   DoubleType(),  False),
])

categories_rows = [
    ("5411", "Groceries",  8500, 1.05, 1.15,  52.00),
    ("5541", "Fuel",       4200, 1.02, 1.05,  45.50),
    ("5812", "Dining",     6300, 1.30, 1.30,  38.75),
    ("4722", "Travel",     1800, 1.25, 1.50, 320.00),
    ("6011", "ATM",        3100, 1.08, 1.10, 120.00),
    ("5999", "Ecommerce",  7400, 1.18, 1.55,  95.40),
    ("4900", "Utilities",  2200, 0.95, 1.02, 145.25),
    ("8011", "Healthcare", 1500, 0.90, 1.08, 180.00),
]

categories_df = spark.createDataFrame(categories_rows, schema=categories_schema)

(categories_df.write
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(merchant_cats_table))

print(f"Wrote {spark.table(merchant_cats_table).count()} rows to {merchant_cats_table}")
display(spark.table(merchant_cats_table))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.3 — `daily_transactions` time series *(the forecasting target)*
# MAGIC
# MAGIC This is the **central table** of the demo. We build a long-format time series of `(txn_date, mcc_code) → (transaction_count, dollar_volume)` spanning **730 days × 8 MCCs ≈ 5,840 rows**.
# MAGIC
# MAGIC #### Signal layers
# MAGIC
# MAGIC The simulated daily count for each `(date, category)` is:
# MAGIC
# MAGIC ```
# MAGIC count = base_volume
# MAGIC       × weekly_factor      -- weekend lift per category
# MAGIC       × yearly_factor      -- sinusoidal, ±10% over the year
# MAGIC       × holiday_factor     -- Thanksgiving week + Christmas week
# MAGIC       × trend              -- +15% growth across the full window
# MAGIC       × noise              -- ±5% Gaussian-ish jitter
# MAGIC ```
# MAGIC
# MAGIC | Layer | Period | Captured by `ai_forecast()` via |
# MAGIC | --- | --- | --- |
# MAGIC | Weekly seasonality | 7 days | automatic detection / `weekly_order` parameter |
# MAGIC | Yearly seasonality | 365 days | automatic detection on long-enough series |
# MAGIC | Holiday lift | discrete dates | shows up as residual / wider intervals near year-end |
# MAGIC | Trend | monotonic | built-in piecewise-linear trend term |
# MAGIC | Noise | i.i.d. | residual / prediction interval |
# MAGIC
# MAGIC > **Tip:** because the noise is small relative to the seasonal signal, you'll see tight prediction intervals when we call `ai_forecast()` later — a good sanity check that the model is fitting the simulated structure.

# COMMAND ----------

# Date spine: 2024-01-01 .. 2025-12-30 (730 days, ~2 years)
START_DATE = "2024-01-01"
NUM_DAYS = 730

date_spine = (
    spark.range(NUM_DAYS)
    .select(
        F.date_add(F.lit(START_DATE).cast("date"), F.col("id").cast("int")).alias("txn_date")
    )
)

# One row per (date, category)
ts = date_spine.crossJoin(spark.table(merchant_cats_table))

PI = 3.14159265358979

ts = (
    ts
    .withColumn("dow",   F.dayofweek("txn_date"))   # 1=Sun, 7=Sat
    .withColumn("doy",   F.dayofyear("txn_date"))
    .withColumn("month", F.month("txn_date"))
    .withColumn("day",   F.dayofmonth("txn_date"))
    # Weekly factor: weekend lift on Sat/Sun, slight midweek dip baseline
    .withColumn(
        "weekly_factor",
        F.when(F.col("dow").isin(1, 7), F.col("weekend_lift")).otherwise(F.lit(1.0))
    )
    # Yearly factor: ±10% sinusoid, peak in mid-summer
    .withColumn(
        "yearly_factor",
        F.lit(1.0) + F.lit(0.10) * F.sin(F.lit(2.0 * PI) * F.col("doy") / F.lit(365.0))
    )
    # Holiday factor: Black Friday week (Nov 25-29) and Christmas week (Dec 20-26)
    .withColumn(
        "holiday_factor",
        F.when((F.col("month") == 11) & (F.col("day").between(25, 29)), F.col("holiday_lift") * F.lit(0.95))
         .when((F.col("month") == 12) & (F.col("day").between(20, 26)), F.col("holiday_lift"))
         .otherwise(F.lit(1.0))
    )
    # Trend: linear +15% across 730 days
    .withColumn(
        "trend",
        F.lit(1.0) + (F.datediff(F.col("txn_date"), F.lit(START_DATE).cast("date")) / F.lit(730.0)) * F.lit(0.15)
    )
    # Noise: ±5% uniform jitter, deterministic seed
    .withColumn("noise", F.lit(1.0) + (F.rand(seed=17) - F.lit(0.5)) * F.lit(0.10))
    # Final transaction_count
    .withColumn(
        "transaction_count",
        F.round(
            F.col("base_volume")
            * F.col("weekly_factor")
            * F.col("yearly_factor")
            * F.col("holiday_factor")
            * F.col("trend")
            * F.col("noise")
        ).cast("int")
    )
    # Dollar volume = count * avg_ticket * small ticket-size jitter
    .withColumn(
        "dollar_volume",
        F.round(
            F.col("transaction_count") * F.col("avg_ticket")
            * (F.lit(1.0) + (F.rand(seed=23) - F.lit(0.5)) * F.lit(0.06)),
            2,
        )
    )
    .select(
        F.col("txn_date").cast("timestamp").alias("txn_ts"),
        "txn_date",
        "mcc_code",
        "category",
        "transaction_count",
        "dollar_volume",
    )
)

(ts.write
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .partitionBy("mcc_code")
    .saveAsTable(daily_txn_table))

print(f"Wrote {spark.table(daily_txn_table).count()} rows to {daily_txn_table}")
display(spark.table(daily_txn_table).orderBy("txn_date", "mcc_code").limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.4 — `loans` portfolio
# MAGIC
# MAGIC A 300-row loan book that joins back to `customers`. Useful later for cross-feature demos (e.g. forecasting transaction volume *for customers with active loans*).
# MAGIC
# MAGIC | Column | Notes |
# MAGIC | --- | --- |
# MAGIC | `loan_id` | `LN_000001` … `LN_000300` |
# MAGIC | `customer_id` | FK to `customers` |
# MAGIC | `principal` | $5K – $250K, log-skewed toward smaller loans |
# MAGIC | `interest_rate` | 3.5% – 12.0% |
# MAGIC | `term_months` | 12 / 24 / 36 / 60 / 120 / 240 / 360 |
# MAGIC | `collateral_type` | `unsecured` / `auto` / `home` / `securities` |
# MAGIC | `default_risk` | model-derived score 0.00 – 1.00 |
# MAGIC | `status` | `active` (80%) / `closed` (15%) / `delinquent` (5%) |

# COMMAND ----------

collateral_types = ["unsecured", "auto", "home", "securities"]
term_choices     = [12, 24, 36, 60, 120, 240, 360]

collateral_arr = F.array(*[F.lit(x) for x in collateral_types])
term_arr       = F.array(*[F.lit(x) for x in term_choices])

loans_df = (
    spark.range(1, 301).withColumnRenamed("id", "loan_idx")
    .withColumn("loan_id", F.format_string("LN_%06d", F.col("loan_idx")))
    .withColumn(
        "customer_id",
        F.format_string("CUST_%06d", (F.abs(F.hash(F.col("loan_idx") + F.lit(11))) % 500) + 1),
    )
    .withColumn("principal", F.round(F.lit(5000) + F.rand(seed=101) * F.lit(245000), 2))
    .withColumn("interest_rate", F.round(F.lit(3.5) + F.rand(seed=103) * F.lit(8.5), 3))
    .withColumn("term_months", term_arr[F.abs(F.hash(F.col("loan_idx") + F.lit(83))) % len(term_choices)])
    .withColumn("collateral_type",
                collateral_arr[F.abs(F.hash(F.col("loan_idx") + F.lit(89))) % len(collateral_types)])
    .withColumn("default_risk", F.round(F.rand(seed=107), 4))
    .withColumn("status_roll", F.rand(seed=109))
    .withColumn(
        "status",
        F.when(F.col("status_roll") < 0.80, "active")
         .when(F.col("status_roll") < 0.95, "closed")
         .otherwise("delinquent"),
    )
    .withColumn("days_back", F.abs(F.hash(F.col("loan_idx") + F.lit(97))) % 1460)
    .withColumn(
        "origination_date",
        F.date_sub(F.lit("2026-01-01").cast("date"), F.col("days_back")),
    )
    .select(
        "loan_id", "customer_id", "principal", "interest_rate", "term_months",
        "collateral_type", "default_risk", "origination_date", "status",
    )
)

(loans_df.write
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(loans_table))

print(f"Wrote {spark.table(loans_table).count()} rows to {loans_table}")
display(spark.table(loans_table).limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.5 — `compliance_reviews` audit trail
# MAGIC
# MAGIC 400 audit events covering the major regulatory regimes a regional bank tracks. Most reviews **pass** (~80%) — mirroring real-world distributions where escalations are the exception, not the norm.
# MAGIC
# MAGIC | Column | Notes |
# MAGIC | --- | --- |
# MAGIC | `audit_id` | `AUD_000001` … `AUD_000400` |
# MAGIC | `entity_type` | `customer` or `loan` |
# MAGIC | `entity_id` | FK to `customers.customer_id` or `loans.loan_id` |
# MAGIC | `regulation` | `AML` / `KYC` / `PCI-DSS` / `SOX` / `GDPR` |
# MAGIC | `check_status` | `pass` (80%) / `pending` (15%) / `fail` (5%) |
# MAGIC | `reviewer` | initials of the (synthetic) reviewing analyst |
# MAGIC | `review_date` | within the last 18 months |
# MAGIC | `findings_summary` | short canned phrase describing the outcome |

# COMMAND ----------

regulations = ["AML", "KYC", "PCI-DSS", "SOX", "GDPR"]
reviewers   = ["AB", "CD", "EF", "GH", "IJ", "KL", "MN", "OP", "QR", "ST"]
findings_pass    = ["No issues identified", "Documentation complete", "Within thresholds",
                    "Controls operating effectively", "Periodic review confirmed"]
findings_pending = ["Awaiting customer documents", "Manual review queued",
                    "Escalated to senior analyst", "Follow-up scheduled"]
findings_fail    = ["Threshold exceeded — investigate", "Missing required documents",
                    "Possible structuring detected", "Sanctions screening hit",
                    "Control gap identified"]

reg_arr      = F.array(*[F.lit(x) for x in regulations])
reviewer_arr = F.array(*[F.lit(x) for x in reviewers])
fp_arr  = F.array(*[F.lit(x) for x in findings_pass])
fpe_arr = F.array(*[F.lit(x) for x in findings_pending])
ff_arr  = F.array(*[F.lit(x) for x in findings_fail])

compliance_df = (
    spark.range(1, 401).withColumnRenamed("id", "audit_idx")
    .withColumn("audit_id", F.format_string("AUD_%06d", F.col("audit_idx")))
    .withColumn("entity_roll", F.rand(seed=131))
    .withColumn(
        "entity_type",
        F.when(F.col("entity_roll") < 0.70, "customer").otherwise("loan"),
    )
    .withColumn(
        "entity_id",
        F.when(
            F.col("entity_type") == "customer",
            F.format_string("CUST_%06d", (F.abs(F.hash(F.col("audit_idx") + F.lit(137))) % 500) + 1),
        ).otherwise(
            F.format_string("LN_%06d", (F.abs(F.hash(F.col("audit_idx") + F.lit(139))) % 300) + 1),
        ),
    )
    .withColumn("regulation", reg_arr[F.abs(F.hash(F.col("audit_idx") + F.lit(149))) % len(regulations)])
    .withColumn("status_roll", F.rand(seed=151))
    .withColumn(
        "check_status",
        F.when(F.col("status_roll") < 0.80, "pass")
         .when(F.col("status_roll") < 0.95, "pending")
         .otherwise("fail"),
    )
    .withColumn(
        "reviewer",
        reviewer_arr[F.abs(F.hash(F.col("audit_idx") + F.lit(157))) % len(reviewers)],
    )
    .withColumn("days_back", F.abs(F.hash(F.col("audit_idx") + F.lit(163))) % 540)
    .withColumn(
        "review_date",
        F.date_sub(F.lit("2026-01-01").cast("date"), F.col("days_back")),
    )
    .withColumn(
        "findings_summary",
        F.when(F.col("check_status") == "pass",
               fp_arr[F.abs(F.hash(F.col("audit_idx") + F.lit(167))) % len(findings_pass)])
         .when(F.col("check_status") == "pending",
               fpe_arr[F.abs(F.hash(F.col("audit_idx") + F.lit(173))) % len(findings_pending)])
         .otherwise(
               ff_arr[F.abs(F.hash(F.col("audit_idx") + F.lit(179))) % len(findings_fail)]),
    )
    .select(
        "audit_id", "entity_type", "entity_id", "regulation",
        "check_status", "reviewer", "review_date", "findings_summary",
    )
)

(compliance_df.write
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(compliance_table))

print(f"Wrote {spark.table(compliance_table).count()} rows to {compliance_table}")
display(spark.table(compliance_table).limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.6 — Validation: row counts, sample rows, distributions
# MAGIC
# MAGIC Before moving on to `ai_forecast()`, confirm that:
# MAGIC
# MAGIC 1. **Row counts** match the table above
# MAGIC 2. **Distributions** look realistic (most customers low-risk, most reviews pass, etc.)
# MAGIC 3. **Time series coverage** spans the full 730 days for *every* category — `ai_forecast()` requires complete series per group
# MAGIC 4. **Seasonality is visible** in the daily aggregates — a quick weekday/weekend split is enough to spot it
# MAGIC
# MAGIC > If any check fails, re-run the relevant cell above. The seeded `F.rand()` calls make every run deterministic.

# COMMAND ----------

print("=" * 60)
print("ROW COUNTS")
print("=" * 60)

for tbl in [customers_table, merchant_cats_table, daily_txn_table,
            loans_table, compliance_table]:
    n = spark.table(tbl).count()
    print(f"  {tbl:<60s}  {n:>8,d} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC #### Customer distributions

# COMMAND ----------

print("Risk-rating distribution:")
display(
    spark.table(customers_table)
        .groupBy("risk_rating").count()
        .orderBy(F.col("count").desc())
)

print("Region x account_type cross-tab:")
display(
    spark.table(customers_table)
        .groupBy("region", "account_type").count()
        .orderBy("region", "account_type")
)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Time-series coverage check
# MAGIC
# MAGIC Each MCC must have exactly **730 daily rows** and a min/max date covering 2024-01-01 → 2025-12-30. Any gap here will cause `ai_forecast()` to either drop the series or impute — neither of which we want for the demo.

# COMMAND ----------

display(
    spark.table(daily_txn_table)
        .groupBy("mcc_code", "category")
        .agg(
            F.count("*").alias("days"),
            F.min("txn_date").alias("first_date"),
            F.max("txn_date").alias("last_date"),
            F.round(F.avg("transaction_count"), 1).alias("avg_daily_count"),
            F.round(F.avg("dollar_volume"), 2).alias("avg_daily_dollars"),
        )
        .orderBy("category")
)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Seasonality sanity-check
# MAGIC
# MAGIC We expect weekend volume to differ from weekday volume per category. Categories with `weekend_lift > 1.0` (Dining, Travel, Ecommerce, ATM, Fuel, Groceries) should show a positive weekend delta; Utilities and Healthcare should show the opposite.

# COMMAND ----------

display(
    spark.table(daily_txn_table)
        .withColumn(
            "day_part",
            F.when(F.dayofweek("txn_date").isin(1, 7), "weekend").otherwise("weekday"),
        )
        .groupBy("category", "day_part")
        .agg(F.round(F.avg("transaction_count"), 0).alias("avg_count"))
        .groupBy("category")
        .pivot("day_part", ["weekday", "weekend"])
        .agg(F.first("avg_count"))
        .withColumn("weekend_pct_delta",
                    F.round((F.col("weekend") - F.col("weekday")) / F.col("weekday") * 100, 1))
        .orderBy(F.col("weekend_pct_delta").desc())
)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Loans & compliance distributions

# COMMAND ----------

print("Loan status distribution:")
display(
    spark.table(loans_table)
        .groupBy("status").count()
        .orderBy(F.col("count").desc())
)

print("Compliance check_status x regulation:")
display(
    spark.table(compliance_table)
        .groupBy("regulation", "check_status").count()
        .orderBy("regulation", "check_status")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Data generation summary
# MAGIC
# MAGIC Five tables are now live in Unity Catalog and ready for the forecasting demo:
# MAGIC
# MAGIC - `customers`, `merchant_categories`, `loans`, `compliance_reviews` provide the **dimensional context** for any drill-down or filter.
# MAGIC - `daily_transactions` is the **input we'll feed to `ai_forecast()`** in the next section — long-format, 8 groups, ~730 daily observations per group, embedded weekly + yearly + holiday seasonality + trend.
# MAGIC
# MAGIC > **Next up:** a single SQL statement that produces a 12-week forecast per MCC, complete with prediction intervals — no model training, no MLflow, no Python.

# COMMAND ----------

print("DATAGEN_COMPLETE")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 — Reshape to a Forecast-Ready Daily Series
# MAGIC
# MAGIC `ai_forecast()` only asks for three things from your input table:
# MAGIC
# MAGIC | Role           | Column we'll use            | Notes                                    |
# MAGIC |----------------|-----------------------------|------------------------------------------|
# MAGIC | Time column    | `txn_date` (`DATE`)         | Daily grain — `DATE`, `TIMESTAMP`, or `TIMESTAMP_NTZ` all work |
# MAGIC | Value column   | `txn_count`, `txn_dollars`  | Numeric — counts, amounts, ratios, etc.  |
# MAGIC | Group column   | `merchant_category` (later) | Optional — forecast many series at once  |
# MAGIC
# MAGIC The `daily_transactions` table from Step 1 already has the right shape — we just rename a few columns into the canonical forecast schema and write a small Delta table called `daily_txn_volume`. Every downstream `ai_forecast()` call in this notebook reads from that table.
# MAGIC
# MAGIC > **Why this matters:** A finance analyst chartered with "predict next quarter's transaction volume per category" historically spent a sprint wiring up Prophet, MLflow, and a job. With `ai_forecast()` the entire pipeline collapses into *aggregate → call function → query*. This step is the only data-prep work you'll do in the whole notebook.

# COMMAND ----------

daily_table = f"{catalog}.{schema}.daily_txn_volume"

spark.sql(f"""
    CREATE OR REPLACE TABLE {daily_table} AS
    SELECT
        txn_date,
        category          AS merchant_category,
        transaction_count AS txn_count,
        dollar_volume     AS txn_dollars
    FROM {catalog}.{schema}.daily_transactions
""")

print(f"Wrote forecast-ready series: {daily_table}")
display(spark.sql(f"""
    SELECT merchant_category,
           MIN(txn_date)            AS first_day,
           MAX(txn_date)            AS last_day,
           COUNT(*)                 AS days,
           ROUND(AVG(txn_count), 1) AS avg_daily_count,
           ROUND(AVG(txn_dollars),0) AS avg_daily_dollars
    FROM {daily_table}
    GROUP BY merchant_category
    ORDER BY merchant_category
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Compute compatibility check
# MAGIC
# MAGIC `ai_forecast()` is a Databricks **SQL** TVF — it runs on **Pro** or **Serverless SQL warehouses**, not on classic compute or older preview gates. The cell below runs a tiny probe and sets `AI_FORECAST_ENABLED`. Every step from here on either runs the live `ai_forecast()` query, or — if the function is disabled in this environment — prints a clear skip message so the demo still completes end-to-end.
# MAGIC
# MAGIC > **If you see "skipped" messages below**, attach this notebook to a Pro/Serverless SQL Warehouse, or open the SQL editor and run the inline SQL there.

# COMMAND ----------

AI_FORECAST_ENABLED = True
try:
    spark.sql(f"""
        SELECT *
        FROM AI_FORECAST(
                observed => TABLE(
                    SELECT txn_date, txn_count
                    FROM {catalog}.{schema}.daily_txn_volume
                    WHERE merchant_category = 'Groceries'
                ),
                horizon  => (SELECT MAX(txn_date) + INTERVAL 7 DAYS
                             FROM {catalog}.{schema}.daily_txn_volume),
                time_col  => 'txn_date',
                value_col => 'txn_count'
             )
        LIMIT 1
    """).collect()
    print("ai_forecast() is available in this environment — running all forecast steps live.")
except Exception as e:
    msg = str(e)
    if "AI_FUNCTION_PREVIEW" in msg or "ai_forecast" in msg.lower():
        AI_FORECAST_ENABLED = False
        print("ai_forecast() is NOT enabled in this environment.")
        print("Continuing with a graceful fallback — each forecast step will print its SQL and skip execution.")
        print("To run live: attach to a Pro/Serverless SQL Warehouse with AI functions enabled.")
    else:
        raise

def run_forecast(sql, label):
    """Run ai_forecast SQL or print a clear skip message and the SQL itself if disabled."""
    if AI_FORECAST_ENABLED:
        return spark.sql(sql)
    print(f"-- {label} (skipped: ai_forecast not enabled in this environment) --")
    print(sql.strip())
    return None

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 — Your First `ai_forecast()` Call: One Series, One SQL Statement
# MAGIC
# MAGIC `ai_forecast()` is a **table-valued function (TVF)** — it accepts a table reference and returns a table you can `SELECT FROM`. The simplest possible call asks four questions:
# MAGIC
# MAGIC 1. *Which historical rows?* → `observed => TABLE(...)`
# MAGIC 2. *How far into the future?* → `horizon => '...'`
# MAGIC 3. *Which column has the timestamp?* → `time_col => 'txn_date'`
# MAGIC 4. *Which column has the value to forecast?* → `value_col => 'txn_count'`
# MAGIC
# MAGIC Below we forecast **just the `Groceries` category** for **84 future days (12 weeks)**. The result includes the point forecast (`txn_count_forecast`) plus a default 95% prediction interval (`txn_count_lower`, `txn_count_upper`).
# MAGIC
# MAGIC > **Tip:** The `horizon` argument is *right-exclusive* — pass either an absolute date/timestamp or a future cutoff that's strictly greater than `MAX(time_col)` of the input.
# MAGIC
# MAGIC **Why this matters:** This is the moment a forecasting "project" becomes a forecasting *query*. No notebook, no model registry, no scheduled job — just SQL.

# COMMAND ----------

_step3_df = run_forecast(f"""
    SELECT *
    FROM AI_FORECAST(
            observed => TABLE(
                SELECT txn_date, txn_count
                FROM {catalog}.{schema}.daily_txn_volume
                WHERE merchant_category = 'Groceries'
            ),
            horizon  => (SELECT MAX(txn_date) + INTERVAL 84 DAYS
                         FROM {catalog}.{schema}.daily_txn_volume),
            time_col  => 'txn_date',
            value_col => 'txn_count'
         )
    ORDER BY txn_date
""", "Step 3: single-series forecast for Groceries")

if _step3_df is not None:
    display(_step3_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 — Forecast Every MCC Category in a Single Statement
# MAGIC
# MAGIC The real superpower of `ai_forecast()` is the `group_col` argument — pass an array of grouping columns and Databricks will fit an **independent model per group** in parallel, returning the union of all forecasts. No loops. No UDFs. No stitching.
# MAGIC
# MAGIC Here we forecast all **8 merchant categories** at once. Notice that we also:
# MAGIC
# MAGIC - Tighten the prediction interval to **80%** with `prediction_interval_width => 0.8` (handy for capacity planning where you want a less conservative band).
# MAGIC - Pin a `seed` so the run is reproducible across teams and CI pipelines.
# MAGIC
# MAGIC Expected output schema:
# MAGIC
# MAGIC | Column                   | Description                                |
# MAGIC |--------------------------|--------------------------------------------|
# MAGIC | `merchant_category`      | One row per group + forecast date          |
# MAGIC | `txn_date`               | Future timestamp                           |
# MAGIC | `txn_count_forecast`     | Point estimate                             |
# MAGIC | `txn_count_lower`        | 10th percentile (with 80% PI)              |
# MAGIC | `txn_count_upper`        | 90th percentile                            |
# MAGIC
# MAGIC > **Best practice:** Persist multi-group forecast output to its own Delta table (we do that here) so dashboards and downstream jobs can query the "official" forecast snapshot without re-running the model.

# COMMAND ----------

forecast_table = f"{catalog}.{schema}.txn_forecast_per_mcc"

_ = run_forecast(f"""
    CREATE OR REPLACE TABLE {forecast_table} AS
    SELECT *
    FROM AI_FORECAST(
            observed => TABLE({catalog}.{schema}.daily_txn_volume),
            horizon  => (SELECT MAX(txn_date) + INTERVAL 84 DAYS
                         FROM {catalog}.{schema}.daily_txn_volume),
            time_col  => 'txn_date',
            value_col => 'txn_count',
            group_col => ARRAY('merchant_category'),
            prediction_interval_width => 0.8,
            seed => 42
         )
""", "Step 4: per-MCC forecast → persist to Delta")

if AI_FORECAST_ENABLED:
    print(f"Forecast persisted to {forecast_table}")
    display(spark.sql(f"""
        SELECT merchant_category,
               COUNT(*)                         AS forecast_days,
               MIN(txn_date)                    AS first_forecast_day,
               MAX(txn_date)                    AS last_forecast_day,
               ROUND(AVG(txn_count_forecast),0) AS avg_predicted_count
        FROM {forecast_table}
        GROUP BY merchant_category
        ORDER BY avg_predicted_count DESC
    """))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 — Forecasting Across Tables: Transactions + Loans in One View
# MAGIC
# MAGIC Real banking analytics rarely live in a single table. A **balance sheet view** of next quarter usually needs both the *flow* of card transactions *and* the *flow* of loan disbursements. With `ai_forecast()`, multi-table forecasting is just: `UNION ALL` your time series, then call the function with `group_col` set to the metric label.
# MAGIC
# MAGIC The pattern below:
# MAGIC
# MAGIC 1. Aggregates **daily card transaction dollars** from `daily_txn_volume`.
# MAGIC 2. Aggregates **daily loan principal disbursed** from `loans` using `origination_date`.
# MAGIC 3. Stacks both with a `metric` column (`'card_volume'` vs `'loan_disbursement'`).
# MAGIC 4. Forecasts both metrics in **one** `ai_forecast()` call.
# MAGIC
# MAGIC > **Why this matters:** A treasurer doesn't care which Delta table the number came from — they care about a single forward-looking view. This pattern lets `ai_forecast()` produce a unified flow forecast without a single line of Python.

# COMMAND ----------

unified_view = f"{catalog}.{schema}.bank_daily_metrics"
spark.sql(f"""
    CREATE OR REPLACE VIEW {unified_view} AS
    SELECT txn_date AS metric_date,
           'card_volume' AS metric,
           SUM(txn_dollars) AS value
    FROM {catalog}.{schema}.daily_txn_volume
    GROUP BY txn_date
    UNION ALL
    SELECT CAST(origination_date AS DATE) AS metric_date,
           'loan_disbursement'            AS metric,
           SUM(principal)                 AS value
    FROM {catalog}.{schema}.loans
    WHERE origination_date IS NOT NULL
    GROUP BY origination_date
""")

_step5_df = run_forecast(f"""
    SELECT *
    FROM AI_FORECAST(
            observed => TABLE({unified_view}),
            horizon  => (SELECT MAX(metric_date) + INTERVAL 60 DAYS FROM {unified_view}),
            time_col  => 'metric_date',
            value_col => 'value',
            group_col => ARRAY('metric'),
            prediction_interval_width => 0.9
         )
    ORDER BY metric, metric_date
""", "Step 5: unified card-volume + loan-disbursement forecast")

if _step5_df is not None:
    display(_step5_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 — Tuning Seasonality & Bounds via the `parameters` JSON
# MAGIC
# MAGIC `ai_forecast()` exposes its model knobs via a single JSON-string `parameters` argument. The most useful keys for a banking workload:
# MAGIC
# MAGIC | Key | Type | Purpose |
# MAGIC | --- | --- | --- |
# MAGIC | `global_floor` | number | Lower bound for fitting — set to `0` for non-negative metrics like counts |
# MAGIC | `global_cap` | number | Upper bound — useful for saturating-growth series |
# MAGIC | `daily_order` | int or `"auto"` | Fourier order of the daily seasonal term (`0` to disable) |
# MAGIC | `weekly_order` | int or `"auto"` | Fourier order of the weekly seasonal term (`0` to disable) |
# MAGIC
# MAGIC Below we:
# MAGIC
# MAGIC 1. Force a **non-negative floor** of `0` — transaction counts can never go below zero.
# MAGIC 2. Use `frequency => 'D'` to declare daily cadence explicitly (skips inference and is faster).
# MAGIC 3. Set `weekly_order => "auto"` so the model picks the strongest weekly Fourier order, and `daily_order => 0` because daily-cadence data has no within-day seasonality to learn.
# MAGIC
# MAGIC > **Best practice:** Always set `global_floor` for **counts** and `global_cap` for **bounded ratios** (e.g. utilization %). It's the cheapest way to keep a forecast from suggesting negative ATM withdrawals or 130% capacity.

# COMMAND ----------

_step6_df = run_forecast(f"""
    SELECT merchant_category, txn_date,
           ROUND(txn_count_forecast, 0) AS txn_count_forecast,
           ROUND(txn_count_lower,    0) AS txn_count_lower,
           ROUND(txn_count_upper,    0) AS txn_count_upper
    FROM AI_FORECAST(
            observed => TABLE(
                SELECT txn_date, merchant_category, txn_count
                FROM {catalog}.{schema}.daily_txn_volume
                WHERE merchant_category IN ('Groceries', 'Travel', 'Ecommerce')
            ),
            horizon  => (SELECT MAX(txn_date) + INTERVAL 84 DAYS
                         FROM {catalog}.{schema}.daily_txn_volume),
            time_col  => 'txn_date',
            value_col => 'txn_count',
            group_col => ARRAY('merchant_category'),
            frequency => 'D',
            prediction_interval_width => 0.95,
            parameters => '{{"global_floor": 0, "weekly_order": "auto", "daily_order": 0}}',
            seed => 7
         )
    ORDER BY merchant_category, txn_date
""", "Step 6: tuned parameters (floor + weekly_order + daily_order=0)")

if _step6_df is not None:
    display(_step6_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7 — Edge Cases: NULL Gaps, Sparse Series & Short Histories
# MAGIC
# MAGIC Production data is messy. `ai_forecast()` gives you predictable behavior for the three failure modes you'll actually hit:
# MAGIC
# MAGIC | Scenario                       | What `ai_forecast()` does                           | What you should do                              |
# MAGIC |--------------------------------|-----------------------------------------------------|-------------------------------------------------|
# MAGIC | Missing days inside the series | Treats `NULL` rows as missing — the auto-frequency detector can get confused on sparse data | Pre-aggregate onto a **dense spine** with a calendar `LEFT JOIN` and `COALESCE(value, 0)` |
# MAGIC | A group has only a few rows    | Falls back to a simpler model — wider intervals reflect the higher uncertainty | Drop or merge tiny groups before forecasting    |
# MAGIC | A group has *zero* rows        | That group is silently absent from the output       | Validate group coverage with `COUNT(DISTINCT)` post-hoc |
# MAGIC
# MAGIC The query below intentionally constructs a **degenerate input** — three series with very different sample sizes and an injected NULL — to show how the function copes. Inspect the output: notice that the under-resourced `niche_pilot` group still produces a forecast, but with a wider interval reflecting the higher uncertainty.
# MAGIC
# MAGIC > **Gotcha:** If `value_col` is entirely `NULL` for a group, that group is dropped. Wrap with `COALESCE(value, 0)` only if zero is genuinely the right imputation — for transaction counts it usually is; for *prices*, almost never.

# COMMAND ----------

degenerate_view = f"{catalog}.{schema}.degenerate_demo"
spark.sql(f"""
    CREATE OR REPLACE VIEW {degenerate_view} AS
    SELECT txn_date, 'healthy_series' AS series_id, CAST(txn_count AS DOUBLE) AS value
    FROM {catalog}.{schema}.daily_txn_volume
    WHERE merchant_category = 'Groceries'
    UNION ALL
    SELECT txn_date, 'has_null_gap' AS series_id,
           CAST(CASE WHEN dayofmonth(txn_date) BETWEEN 10 AND 12 THEN NULL ELSE txn_count END AS DOUBLE) AS value
    FROM {catalog}.{schema}.daily_txn_volume
    WHERE merchant_category = 'Fuel'
    UNION ALL
    SELECT txn_date, 'niche_pilot' AS series_id, CAST(txn_count AS DOUBLE) AS value
    FROM {catalog}.{schema}.daily_txn_volume
    WHERE merchant_category = 'Utilities'
      AND txn_date >= DATE'2025-11-01'
""")

_step7_df = run_forecast(f"""
    SELECT series_id,
           COUNT(*)                                    AS n_forecast_rows,
           ROUND(AVG(value_forecast), 1)               AS avg_forecast,
           ROUND(AVG(value_upper - value_lower), 1)    AS avg_interval_width
    FROM AI_FORECAST(
            observed => TABLE({degenerate_view}),
            horizon  => (SELECT MAX(txn_date) + INTERVAL 30 DAYS FROM {degenerate_view}),
            time_col  => 'txn_date',
            value_col => 'value',
            group_col => ARRAY('series_id'),
            parameters => '{{"global_floor": 0}}'
         )
    GROUP BY series_id
    ORDER BY series_id
""", "Step 7: degenerate-input edge cases")

if _step7_df is not None:
    display(_step7_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8 — Operational View: Capacity Planning for the Next 12 Weeks
# MAGIC
# MAGIC Forecasts only matter when they answer a **business question**. The query below is the kind of thing a fraud team or a capacity planner would actually run on a Monday morning, joining the persisted forecast back to history to produce a single decision-ready table.
# MAGIC
# MAGIC For each merchant category we compute:
# MAGIC
# MAGIC 1. The **trailing 28-day average** as the recent baseline.
# MAGIC 2. The **next-12-week forecast** (point + upper bound).
# MAGIC 3. The implied **week-over-week growth** vs. the trailing baseline.
# MAGIC 4. A **capacity flag** — categories where the upper bound exceeds 130% of baseline are tagged for fraud-baseline recalibration.
# MAGIC
# MAGIC > **Why this matters:** This is the bridge between "we have a forecast table" and "ops makes a decision." Save the query as a **Lakeview dashboard tile** and the entire bank can self-serve next-quarter capacity plans without filing a ticket.

# COMMAND ----------

if AI_FORECAST_ENABLED and spark.catalog.tableExists(forecast_table):
    display(spark.sql(f"""
        WITH baseline AS (
            SELECT merchant_category,
                   AVG(txn_count) AS recent_avg_count
            FROM {catalog}.{schema}.daily_txn_volume
            WHERE txn_date >= (SELECT MAX(txn_date) - INTERVAL 28 DAYS
                               FROM {catalog}.{schema}.daily_txn_volume)
            GROUP BY merchant_category
        ),
        horizon AS (
            SELECT merchant_category,
                   AVG(txn_count_forecast)             AS avg_forecast_count,
                   MAX(txn_count_upper)                AS peak_upper_bound,
                   PERCENTILE(txn_count_forecast, 0.5) AS median_forecast
            FROM {catalog}.{schema}.txn_forecast_per_mcc
            GROUP BY merchant_category
        )
        SELECT b.merchant_category,
               ROUND(b.recent_avg_count, 0)                                          AS recent_28d_avg,
               ROUND(h.avg_forecast_count, 0)                                        AS next_12w_avg_forecast,
               ROUND(h.peak_upper_bound, 0)                                          AS peak_upper_bound,
               ROUND(100.0 * (h.avg_forecast_count - b.recent_avg_count)
                           / NULLIF(b.recent_avg_count, 0), 1)                       AS pct_change_vs_recent,
               CASE WHEN h.peak_upper_bound > 1.3 * b.recent_avg_count
                    THEN 'RECALIBRATE_FRAUD_BASELINE'
                    ELSE 'within_normal_range' END                                   AS capacity_flag
        FROM baseline b
        JOIN horizon  h USING (merchant_category)
        ORDER BY pct_change_vs_recent DESC
    """))
else:
    print(f"Step 8 skipped: forecast table {forecast_table} not available (ai_forecast disabled in this environment).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 9 — Putting It All Together: An Executive Forecast Snapshot
# MAGIC
# MAGIC The closing query stitches **history + forecast + uncertainty** into a single time-ordered fact table — exactly the shape an AI/BI dashboard or a Genie space wants to consume. Each row carries:
# MAGIC
# MAGIC - `txn_date` — calendar day, past or future.
# MAGIC - `txn_count_actual` — non-NULL only for historical rows.
# MAGIC - `txn_count_forecast` / `txn_count_lower` / `txn_count_upper` — non-NULL only for future rows.
# MAGIC - `series_segment` — an `actual` / `forecast` label so chart libraries can style the two regions differently.
# MAGIC
# MAGIC Because everything lives in Delta, downstream consumers benefit from time travel, ACID guarantees, and Unity Catalog governance — the same controls that protect your transactions table protect the forecasts derived from it.
# MAGIC
# MAGIC > **Closing thought:** With `ai_forecast()`, a forecasting workflow that used to span Python, MLflow, jobs, and a serving endpoint becomes **three SQL artifacts**: an aggregation, a `CREATE TABLE AS ai_forecast(...)`, and a presentation view.

# COMMAND ----------

snapshot_view = f"{catalog}.{schema}.txn_forecast_snapshot"

if AI_FORECAST_ENABLED and spark.catalog.tableExists(forecast_table):
    spark.sql(f"""
        CREATE OR REPLACE VIEW {snapshot_view} AS
        SELECT CAST(txn_date AS DATE)        AS txn_date,
               merchant_category,
               CAST(txn_count AS DOUBLE)     AS txn_count_actual,
               CAST(NULL AS DOUBLE)          AS txn_count_forecast,
               CAST(NULL AS DOUBLE)          AS txn_count_lower,
               CAST(NULL AS DOUBLE)          AS txn_count_upper,
               'actual'                      AS series_segment
        FROM {catalog}.{schema}.daily_txn_volume
        UNION ALL
        SELECT CAST(txn_date AS DATE)        AS txn_date,
               merchant_category,
               CAST(NULL AS DOUBLE)          AS txn_count_actual,
               CAST(txn_count_forecast AS DOUBLE),
               CAST(txn_count_lower    AS DOUBLE),
               CAST(txn_count_upper    AS DOUBLE),
               'forecast'                    AS series_segment
        FROM {catalog}.{schema}.txn_forecast_per_mcc
    """)

    print(f"Executive snapshot view: {snapshot_view}")
    display(spark.sql(f"""
        SELECT series_segment,
               merchant_category,
               COUNT(*)                                    AS n_rows,
               MIN(txn_date)                               AS from_date,
               MAX(txn_date)                               AS to_date,
               ROUND(AVG(COALESCE(txn_count_actual, txn_count_forecast)), 0) AS avg_value
        FROM {snapshot_view}
        GROUP BY series_segment, merchant_category
        ORDER BY merchant_category, series_segment
    """))
else:
    print(f"Step 9 skipped: forecast table {forecast_table} not available (ai_forecast disabled in this environment).")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Summary & Key Takeaways
# MAGIC
# MAGIC | What We Did | Why It Matters |
# MAGIC |---|---|
# MAGIC | **Step 1** — built a 5-table FSI banking data model with embedded weekly + yearly + holiday seasonality | Realistic shape lets the forecaster's seasonality detection actually have something to find |
# MAGIC | **Step 2** — reshaped `daily_transactions` into a forecast-ready `(time, group, value)` long table | This is the *only* data-prep `ai_forecast()` needs — three columns and a horizon |
# MAGIC | **Step 3** — single-series forecast via `ai_forecast()` TVF | Forecasting collapses from a Prophet/MLflow/job pipeline to a single SQL query |
# MAGIC | **Step 4** — multi-group forecast across all 8 MCCs in one statement, persisted to Delta | One model per group, fit in parallel — no UDFs, no looping in Python |
# MAGIC | **Step 5** — multi-metric forecast across `transactions` + `loans` via `UNION ALL` | A treasurer's unified flow forecast without leaving SQL |
# MAGIC | **Step 6** — tuned `parameters` JSON: floor at 0, daily seasonality off | Cheapest way to encode domain knowledge (counts ≥ 0) directly into the model |
# MAGIC | **Step 7** — handled NULL gaps, sparse series, and short histories | Predictable behavior on messy production data — wider intervals, never a crash |
# MAGIC | **Step 8** — operational capacity-planning query with a fraud-recalibration flag | Forecast → decision: the part that actually creates business value |
# MAGIC | **Step 9** — stitched actuals + forecast into a single BI-ready snapshot view | One table that lights up dashboards, Genie spaces, and downstream consumers |
# MAGIC
# MAGIC ### Production Checklist
# MAGIC
# MAGIC > Before deploying this in production, ensure:
# MAGIC > 1. **Compute** — your `ai_forecast()` queries run on a **Pro** or **Serverless** SQL warehouse (Classic warehouses are not supported), and AI functions are enabled at the workspace level
# MAGIC > 2. **Data quality** — every series feeding the forecast is on a **dense calendar** with `COALESCE(value, 0)` for missing rows, so the auto-frequency detector picks the right cadence
# MAGIC > 3. **Bounds** — `parameters => '{"global_floor": 0}'` on counts and dollar amounts; `global_cap` on bounded ratios — never let the model emit physically impossible numbers
# MAGIC > 4. **Reproducibility** — pin `seed` on every scheduled forecast so runs are deterministic across teams and CI pipelines
# MAGIC > 5. **Governance** — persist forecasts to Delta tables under Unity Catalog, not ad-hoc views, so the same access controls and lineage that govern actuals also govern the forecast
# MAGIC > 6. **Observability** — set up Lakehouse Monitoring on the forecast Delta table to alert on drift in `_upper - _lower` (interval widening) or in average forecast vs. trailing actuals
# MAGIC
# MAGIC ### Further Reading
# MAGIC
# MAGIC - [Official `ai_forecast()` Documentation](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_forecast)
# MAGIC - [Unity Catalog Best Practices](https://docs.databricks.com/en/data-governance/unity-catalog/best-practices.html)
# MAGIC - [Lakeview Dashboards](https://docs.databricks.com/en/dashboards/index.html)
# MAGIC - [SQL AI Functions Overview](https://docs.databricks.com/en/large-language-models/ai-functions.html)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Cleanup *(optional)*
# MAGIC
# MAGIC Uncomment the lines below to drop every artifact this notebook created. Useful in CI, sandbox workspaces, or as a teardown step in scheduled runs.

# COMMAND ----------

# Uncomment to clean up
# spark.sql(f"DROP SCHEMA IF EXISTS {catalog}.{schema} CASCADE")
# print(f"Cleaned up {catalog}.{schema}")
