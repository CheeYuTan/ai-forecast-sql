# ai_forecast() — Time Series Forecasting in SQL (GA)

Plug-and-play Databricks demo for `ai_forecast()`, the built-in SQL table-valued function that produces time series forecasts directly from a query — no model training, no MLflow, no Python required.

This demo forecasts 12 weeks of credit-card transaction volume per merchant category for a fictional regional bank. It generates ~2 years of synthetic daily transactions across 8 MCC categories (groceries, fuel, dining, travel, ATM, ecommerce, utilities, healthcare) with weekly + yearly seasonality and a holiday bump, then uses `ai_forecast()` in a single SQL statement to predict per-category transaction counts and dollar volume.

## Quick Start

1. Clone or download this repo.
2. Import `notebooks/ai-forecast-sql-interactive-demo.py` into your Databricks workspace (**Workspace → Import → File**).
3. Attach to **Serverless** compute (environment version 5+) or a **SQL Warehouse**.
4. Run all cells top-to-bottom. The notebook generates synthetic data, runs `ai_forecast()`, and visualizes the results.

## What's Inside

- `notebooks/ai-forecast-sql-interactive-demo.py` — end-to-end interactive demo: synthetic data generation, `ai_forecast()` SQL call, per-group forecasts with prediction intervals, and BI-ready output table.
- `assets/` — screenshots and visuals from the demo run.

## Key Capabilities Demonstrated

- Single SQL call returns forecast, prediction intervals, and metadata for any number of grouped series
- Automatic seasonality detection plus user-specified seasonal periods (daily, weekly, yearly, custom)
- Per-group parameters and exogenous regressors for richer models without writing Python
- Output is a Delta-friendly table you can join, filter, and visualize in AI/BI dashboards

## Prerequisites

- A Databricks workspace on AWS, Azure, or GCP
- Access to **Serverless SQL** or a **SQL Warehouse** (`ai_forecast()` runs as a SQL TVF)
- Permissions to create a schema/table in Unity Catalog (or adjust the catalog/schema in the notebook)

## Documentation

- [`ai_forecast()` reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_forecast)

## Blog Post

📝 _Blog post link coming soon._

## License

MIT — see [LICENSE](LICENSE).
