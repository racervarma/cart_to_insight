# Cart2Insights — Decoding E-Commerce Performance

An end-to-end e-commerce analytics project. Nine related Olist datasets are
cleaned and validated with **pandas**, stored in a relational **SQL** database,
explored with **EDA**, tested with **statistical hypothesis tests**, and surfaced
through an interactive **Streamlit** dashboard that explains every section as
*Observation → Interpretation → Business Impact*.

---

## Table of Contents

- [Objective](#objective)
- [Business Use Cases](#business-use-cases)
- [Dataset](#dataset)
- [Tech Stack](#tech-stack)
- [Repository Structure](#repository-structure)
- [Methodology](#methodology)
- [Statistical Analysis & Findings](#statistical-analysis--findings)
- [Key Business Findings](#key-business-findings)
- [Recommendations](#recommendations)
- [Dashboard](#dashboard)
- [Setup & Installation](#setup--installation)
- [Database Configuration](#database-configuration)
- [Rebuilding the Database](#rebuilding-the-database)
- [Deliverables](#deliverables)
- [Notes & Limitations](#notes--limitations)

---

## Objective

Analyse orders, products, sellers, payments, deliveries, and customer reviews to
understand overall business performance and customer behaviour, then translate
the findings into clear, actionable business insights.

## Business Use Cases

- E-commerce performance monitoring
- Customer behaviour & segmentation
- Sales & revenue optimisation
- Product & seller performance analysis
- Delivery & operational optimisation
- Customer experience improvement
- Data-driven decision making

## Dataset

The project uses the **Olist Brazilian E-Commerce Public Dataset** (9 CSV files),
modelling a real marketplace. Raw files live in `data/raw/`; cleaned files are
written to `data/cleaned/`.

| Table | Grain | Key columns |
|---|---|---|
| `customers` | one row per `customer_id` | `customer_id` (PK), `customer_unique_id`, city, state |
| `orders` | one row per order | `order_id` (PK), `customer_id` (FK), status, timestamps |
| `order_items` | one row per order line | `order_id` + `order_item_id` (PK), `product_id` (FK), `seller_id` (FK), `price`, `freight_value` |
| `order_payments` | one row per payment line | `order_id` (FK), `payment_type`, `payment_installments`, `payment_value` |
| `order_reviews` | one row per review | `order_id` (FK), `review_score`, comments, review dates |
| `products` | one row per product | `product_id` (PK), category, dimensions |
| `sellers` | one row per seller | `seller_id` (PK), city, state |
| `geolocation` | one row per zip prefix coordinate | latitude, longitude, city, state |
| `category_translation` | one row per category | Portuguese → English category name |

Dataset source: <https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>

## Tech Stack

- **Language:** Python 3.10
- **Data manipulation:** pandas, NumPy
- **Statistics:** SciPy (`scipy.stats`)
- **Visualisation:** Matplotlib, Seaborn (EDA notebooks), Plotly (dashboard)
- **Storage & SQL analysis:** SQLite via `sqlite3`
- **Dashboard:** Streamlit

## Repository Structure

```text
cart_to_insights/
├── app.py                          # Streamlit dashboard + parameterised SQL + insight engine
├── cart_to_insight.db              # SQLite database (prebuilt, gitignored)
├── data/
│   ├── raw/                        # raw Olist CSVs (gitignored)
│   └── cleaned/                    # cleaned CSVs (gitignored)
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_quality_analysis.ipynb
│   ├── 03_data_cleaning.ipynb
│   ├── 04_sql_analysis.ipynb       # create DB, define schema, load, verify
│   ├── 05_feature_engineering.ipynb
│   ├── 06_eda.ipynb
│   └── 07_statistical_analysis.ipynb
├── requirements.txt
└── README.md
```

## Methodology

The workflow follows the project steps:

1. **Understand the business problem** — objectives and analysis questions.
2. **Understand the dataset** — load 9 tables, inspect shape, columns, data types, and relationships.
3. **Load raw data** — read all CSVs with pandas; validate structure.
4. **Data quality analysis** — missing values, duplicates, incorrect data types, invalid values, outliers, primary-key uniqueness.
5. **Data cleaning** — impute missing values, remove duplicates, fix data types, format dates, standardise categories, handle invalid values, rename columns.
6. **Store cleaned data in SQL** — create the database, build tables with primary/foreign-key constraints, load cleaned data, verify row counts and referential integrity.
7. **Feature engineering** — total order value, delivery days, delivery delay, customer order count, customer total spending, average order value, seller revenue, seller order count, repeat-customer indicator.
8. **Exploratory Data Analysis** — univariate, bivariate, multivariate, trend, correlation, and distribution analysis.
9. **Statistical analysis** — T-test, one-way ANOVA, and Chi-Square tests (see below).
10. **SQL analysis & Streamlit dashboard** — CTEs, joins, subqueries, `HAVING`, and window functions power an interactive, filterable dashboard.
11. **Business insights** — every dashboard section ends with Observation → Interpretation → Business Impact.

## Statistical Analysis & Findings

| Test | Question | Result | Decision |
|---|---|---|---|
| **Welch T-test** | Do delayed orders receive lower review scores? | Delayed mean **2.57** vs on-time **4.29**; t = −89.38, p < 0.001 (delayed n = 7,661; on-time n = 88,163) | Reject H0 — delays significantly reduce satisfaction |
| **One-way ANOVA** | Does average order value differ across product categories? | F = 187.43, p < 0.001 across **59** categories; highest AOV ≈ **computers (R$ 1,286)** | Reject H0 — spending differs significantly by category |
| **Chi-Square** | Is payment method associated with order status? | χ² = 211.51, df = 21, p ≈ 1.9e-33, Cramér's V = 0.026 | Reject H0 — significant but weak association |

Each test in `07_statistical_analysis.ipynb` follows: define hypothesis →
check assumptions (Levene / expected-cell sizes) → compute p-value →
make a statistical decision → translate into business insight.

## Key Business Findings

- The marketplace generated **R$ 15.8M** across **99,441** orders from **96,096**
  unique customers and **3,095** sellers, at an **AOV of R$ 160.58** and an
  average review score of **4.09 / 5**.
- **91.9%** of delivered orders arrived on time; **8.1%** were delayed, with an
  average delivery time of **12.6 days**.
- Delayed orders average **2.57 vs 4.29** stars — delivery delays are the
  strongest driver of poor customer satisfaction.
- Revenue is geographically and categorically concentrated (São Paulo and a small
  set of categories dominate), highlighting concentration risk and growth headroom.
- Order value varies strongly by category; computers and home appliances drive the
  highest-value baskets.
- Payment method is statistically associated with order status (small effect),
  suggesting different cancellation/processing profiles across methods.

## Recommendations

- Prioritise logistics SLAs in high-delay states to protect review scores and retention.
- Focus inventory and marketing on high-AOV categories; offer financing on big-ticket items.
- Launch retention campaigns to convert first-time buyers into repeat customers.
- Investigate high-risk payment methods at checkout (fraud and cancellation controls).
- Use the dashboard's filters to monitor performance by state, status, and payment method.

## Dashboard

`app.py` is a single self-contained Streamlit application with global sidebar
filters (purchase date range, customer state, order status, payment type). It is
organised into six sections:

1. **Business Overview** — total revenue, orders, customers, sellers, AOV, average review score, order-status mix, payment mix.
2. **Sales Analysis** — monthly revenue/order trend with month-over-month change, revenue by category, top-selling products, sales by location.
3. **Customer Analysis** — customer distribution, spending tiers, repeat vs new customers, top customers.
4. **Seller & Product Analysis** — top sellers, seller revenue and order counts, product/category performance, seller ratings.
5. **Delivery Analysis** — average delivery time, on-time vs delayed split, delivery performance by location, delivery delay vs review score.
6. **Customer Experience** — review-score distribution, reviews by category, rating vs delivery performance.

Every section renders a live **Observation → Interpretation → Business Impact**
block computed from the currently selected filters.

## Setup & Installation

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Additional dependencies required to run the analysis notebooks
pip install scipy matplotlib seaborn
```

Launch the dashboard:

```powershell
streamlit run app.py
```

Then open <http://localhost:8501>.

## Database Configuration

`app.py` resolves the SQLite database path automatically, in this order:

1. `CART2INSIGHT_DB_PATH` environment variable (if set)
2. `./cart_to_insight.db`
3. `./data/cart_to_insight.db`
4. `./data/processed/cart_to_insight.db`
5. `./data/cleaned/cart_to_insight.db`

To point at a custom database without editing code:

```powershell
$env:CART2INSIGHT_DB_PATH = "C:\path\to\cart_to_insight.db"
```

No credentials or secrets are stored in the codebase.

## Rebuilding the Database

1. Download the nine Olist CSV files into `data/raw/`.
2. Run the notebooks in order (`01 → 04`): clean the data, then create the
   schema and load the cleaned data into `cart_to_insight.db`.
3. Start the dashboard with `streamlit run app.py`.

> The notebooks were originally authored in Google Colab and reference paths such
> as `/content/drive/MyDrive/cart_to_insight/...`. To rebuild locally, point those
> paths to the local `data/raw` and `data/cleaned` folders.

## Deliverables

- Analysis notebooks: `notebooks/01` through `notebooks/07`
- SQL-backed interactive dashboard: `app.py`
- Prebuilt SQLite database: `cart_to_insight.db`
- Project documentation and key findings: this README
- Business insights and recommendations: in-app and summarised above

## Notes & Limitations

- The dataset covers Olist orders from **September 2016 to October 2018**; there is no live/real-time feed.
- Storage and SQL analysis use **SQLite** (`sqlite3`), which is portable and requires no credentials.
- Engineered metrics (order value, delivery delay, customer spending, seller revenue, etc.) are computed in SQL at query time.
- Large datasets and the database file are intentionally excluded from version control via `.gitignore`.
