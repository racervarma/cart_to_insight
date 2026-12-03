# Cart2Insights — SQL Analytics & Streamlit Dashboard

Interactive e-commerce analytics dashboard (Steps 10 & 11) in a single self-contained `app.py` backed by the `cart_to_insight.db` SQLite database.

## Project Structure

```text
cart_to_insights/
├── app.py                  # Self-contained SQLite queries, insights engine & Streamlit UI
├── cart_to_insight.db      # Local SQLite database (gitignored)
├── requirements.txt        # Python dependencies
└── README.md
```

## Database Configuration

`app.py` resolves the SQLite database path automatically:
1. `CART2INSIGHT_DB_PATH` environment variable (if set)
2. Fallback local paths: `./cart_to_insight.db`, `./data/cart_to_insight.db`, `./data/processed/cart_to_insight.db`, or `./data/cleaned/cart_to_insight.db`

To specify a custom database path without editing code:

```powershell
$env:CART2INSIGHT_DB_PATH = "C:\path\to\cart_to_insight.db"
```

## Running Locally

1. Activate your virtual environment (or create one):

```powershell
.\venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Launch the Streamlit app:

```powershell
streamlit run app.py
```

## Dashboard Sections

1. **Business Overview**: Revenue, Orders, Unique Customers, Sellers, AOV, Average Review Score, order status mix, and payment mix.
2. **Sales Analysis**: Monthly revenue/order trends with MoM % via `LAG()`, translated category rankings via `DENSE_RANK()`, top products, and state sales.
3. **Customer Analysis**: Geographic customer distribution, spending tiers & histogram, repeat (`order_count > 1`) vs. new buyers, and top customers.
4. **Seller & Product Analysis**: Top sellers by revenue and distinct orders, revenue vs. volume scatter, category unit economics, and seller ratings.
5. **Delivery Analysis**: Average delivery time, on-time vs. delayed (`delivery_delay > 0`) split, state logistics performance, and delay impact on reviews.
6. **Customer Experience**: 1–5 star distribution, best/worst rated categories, and rating vs. delivery speed/delay rates.

Each section renders a live **Observation → Interpretation → Business Impact** block computed from the active sidebar filters.
