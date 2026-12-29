import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="VyapaarIQ 2.0 | MSME Decision Intelligence", page_icon="📊", layout="wide")

# ---------------- Premium visual theme ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#eaf2ff; --muted:#9fb0c9; --panel:#111f35; --line:rgba(148,177,219,.18); }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 12% 0%, #17345a 0%, #0b1424 42%, #08111e 100%); color:var(--ink); }
.block-container {padding-top:1.35rem; padding-bottom:2.5rem; max-width:1500px;}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.035em;}
h1 {font-size:2.15rem !important; font-weight:700 !important;}
h2 {font-size:1.42rem !important;}
p, label, .stCaption {color:#b8c7dc;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#101f35 0%,#091321 100%); border-right:1px solid var(--line);}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#c6d5e9;}
[data-testid="stMetric"] {background:linear-gradient(145deg,rgba(31,57,91,.96),rgba(15,29,49,.96)); border:1px solid rgba(120,170,230,.26); padding:18px 18px 16px; border-radius:18px; box-shadow:0 12px 26px rgba(0,0,0,.24), inset 0 1px 0 rgba(255,255,255,.07); transform:perspective(900px) translateZ(0); transition:transform .22s ease, box-shadow .22s ease;}
[data-testid="stMetric"]:hover {transform:perspective(900px) translateY(-5px) rotateX(2deg); box-shadow:0 20px 35px rgba(0,0,0,.34),0 0 22px rgba(56,189,248,.12);}
[data-testid="stMetricLabel"] {color:#a9c0dc !important; font-weight:600;}
[data-testid="stMetricValue"] {color:#f4f8ff !important; font-family:'Space Grotesk',sans-serif;}
[data-testid="stVerticalBlockBorderWrapper"] {border:1px solid var(--line); border-radius:18px; background:linear-gradient(145deg,rgba(22,42,68,.72),rgba(10,22,38,.78)); box-shadow:0 14px 30px rgba(0,0,0,.16);}
.stButton>button, .stDownloadButton>button {border:1px solid rgba(89,190,255,.4); border-radius:12px; background:linear-gradient(135deg,#1677c8,#6558d3); color:white; font-weight:700; box-shadow:0 8px 18px rgba(30,111,200,.24);}
.stButton>button:hover {border-color:#8bd5ff; color:white; transform:translateY(-2px);}
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {border:1px solid var(--line); border-radius:16px; overflow:hidden; box-shadow:0 10px 24px rgba(0,0,0,.14);}
.stAlert {border-radius:14px;}
hr {border-color:var(--line);}
.small-note {color:var(--muted);font-size:.85rem;}
.hero {padding:24px 28px; border-radius:22px; margin:0 0 18px; background:linear-gradient(115deg,rgba(20,107,165,.94),rgba(71,70,163,.92) 58%,rgba(116,65,155,.9)); border:1px solid rgba(255,255,255,.22); box-shadow:0 18px 38px rgba(0,0,0,.25), inset 0 1px 0 rgba(255,255,255,.2);}
.hero h1 {color:white !important; margin:0 0 5px !important;}
.hero p {color:#e2edff !important; margin:0;}
.section-kicker {color:#71d5ff; text-transform:uppercase; font-size:.72rem; font-weight:800; letter-spacing:.14em;}
</style>
""", unsafe_allow_html=True)

# Consistent, colourful Plotly charts across every page.
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = ["#38bdf8", "#8b5cf6", "#34d399", "#f59e0b", "#fb7185", "#a3e635", "#22d3ee"]

# ---------------- Demo sales data ----------------
@st.cache_data
def make_demo_data():
    rng = np.random.default_rng(21)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=730, freq="D")
    products = [
        ("Rice 5kg", "Groceries", 420, 345),
        ("Cooking Oil 1L", "Groceries", 155, 122),
        ("Tea 250g", "Beverages", 125, 88),
        ("Soap Pack", "Household", 110, 72),
        ("Detergent 1kg", "Household", 185, 132),
        ("Biscuits", "Snacks", 30, 18),
        ("Coffee 100g", "Beverages", 190, 142),
        ("Wheat Flour 1kg", "Groceries", 58, 42),
    ]
    rows = []
    for i, day in enumerate(dates):
        weekend = 1.18 if day.day_of_week >= 5 else 1.0
        seasonal = 1 + 0.12 * np.sin(2 * np.pi * day.day_of_year / 365.25)
        growth = 1 + i / len(dates) * 0.18
        n_orders = int(rng.poisson(10 * weekend * seasonal * growth) + 2)
        for _ in range(n_orders):
            name, category, price, cost = products[int(rng.integers(0, len(products)))]
            qty = int(rng.choice([1, 1, 1, 2, 2, 3, 4], p=[.30, .15, .10, .18, .12, .10, .05]))
            rows.append({
                "date": day, "order_id": f"ORD-{i:03d}-{rng.integers(1000,9999)}",
                "product": name, "category": category, "quantity": qty,
                "unit_price": price, "unit_cost": cost,
                "customer_id": f"C{int(rng.integers(1, 181)):03d}",
                "region": rng.choice(["North", "South", "East", "West"])
            })
    return pd.DataFrame(rows)

REQUIRED = ["date", "product", "category", "quantity", "unit_price", "unit_cost", "customer_id"]

def prepare_data(df):
    df = df.copy()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["quantity", "unit_price", "unit_cost"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=REQUIRED)
    df = df[(df["quantity"] >= 0) & (df["unit_price"] >= 0) & (df["unit_cost"] >= 0)]
    if df.empty:
        raise ValueError("No valid sales rows found in the uploaded file.")
    df["revenue"] = df["quantity"] * df["unit_price"]
    df["cost"] = df["quantity"] * df["unit_cost"]
    df["profit"] = df["revenue"] - df["cost"]
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    return df

def money(v):
    return f"₹{float(v):,.0f}"

# ---------------- Sidebar and data source ----------------
st.sidebar.title("📊 VyapaarIQ 2.0")
st.sidebar.caption("MSME Decision Intelligence")
mode = st.sidebar.radio("Sales data", ["Demo grocery store", "Upload my sales data"])
if mode == "Upload my sales data":
    uploaded = st.sidebar.file_uploader("Upload sales CSV or Excel", type=["csv", "xlsx"])
    if uploaded is None:
        st.info("Upload a sales file to continue. Required columns are shown below.")
        st.code("date, product, category, quantity, unit_price, unit_cost, customer_id")
        st.stop()
    try:
        raw = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
        data = prepare_data(raw)
    except Exception as exc:
        st.error(f"Could not read the sales file: {exc}")
        st.stop()
else:
    data = prepare_data(make_demo_data())

latest_date = data["date"].max()
earliest_date = data["date"].min()
total_revenue = data["revenue"].sum()
total_profit = data["profit"].sum()
total_units = data["quantity"].sum()
customers = data["customer_id"].nunique()
margin = total_profit / total_revenue * 100 if total_revenue else 0
monthly = data.groupby("month", as_index=False).agg(revenue=("revenue", "sum"), profit=("profit", "sum"), units=("quantity", "sum"))
product = data.groupby(["product", "category"], as_index=False).agg(
    revenue=("revenue", "sum"), profit=("profit", "sum"), units=("quantity", "sum"),
    unit_price=("unit_price", "median"), unit_cost=("unit_cost", "median")
)

# ---------------- Business inputs ----------------
st.sidebar.divider()
st.sidebar.subheader("Business operating inputs")
st.sidebar.caption("Demo values are assumptions. Enter your shop's real figures for meaningful results.")
monthly_expenses = st.sidebar.number_input("Monthly operating expenses (₹)", min_value=0, value=45000, step=5000)
supplier_payments = st.sidebar.number_input("Supplier payments due this month (₹)", min_value=0, value=30000, step=5000)
cash_available = st.sidebar.number_input("Cash currently available (₹)", min_value=0, value=60000, step=5000)
default_lead = st.sidebar.number_input("Typical supplier lead time (days)", min_value=1, max_value=60, value=7)

# Inventory starter estimates. User can edit these in the Inventory Planner page.
rng_stock = np.random.default_rng(8)
inventory = product[["product", "category", "unit_cost"]].copy()
inventory["current_stock"] = np.maximum(0, np.ceil(product["units"].to_numpy() / max((latest_date-earliest_date).days, 1) * rng_stock.uniform(8, 25, len(product)))).astype(int)
inventory["lead_time_days"] = int(default_lead)
inventory["minimum_stock"] = 0
if "saved_inventory" in st.session_state:
    saved = st.session_state["saved_inventory"]
    if set(saved["product"]) == set(inventory["product"]):
        inventory = saved.copy()

pages = [
    "Executive Overview", "Sales Analytics", "Sales Forecast", "Dead Stock Detector",
    "Smart Inventory Planner", "Cash Flow Risk Monitor", "Pricing & Profit Simulator",
    "AI Risk & Action Engine", "Customer Insights", "Profit Analytics"
]
page = st.sidebar.radio("Navigate", pages)
st.sidebar.caption("Prototype v2.0 • Retail / grocery MSMEs")

# ---------------- Shared calculations ----------------
daily = data.groupby("date", as_index=False)["quantity"].sum()
recent_start = latest_date - pd.Timedelta(days=29)
prior_start = latest_date - pd.Timedelta(days=59)
recent = data[data["date"] >= recent_start]
prior = data[(data["date"] >= prior_start) & (data["date"] < recent_start)]
recent_units = recent.groupby("product")["quantity"].sum()
prior_units = prior.groupby("product")["quantity"].sum()
dead = product[["product", "category", "units", "unit_cost"]].copy()
dead["last_30_days_units"] = dead["product"].map(recent_units).fillna(0)
dead["previous_30_days_units"] = dead["product"].map(prior_units).fillna(0)
dead["estimated_stock_value"] = dead["product"].map(inventory.set_index("product")["current_stock"] * inventory.set_index("product")["unit_cost"])
dead["sales_change_pct"] = np.where(dead["previous_30_days_units"] > 0,
    (dead["last_30_days_units"] - dead["previous_30_days_units"]) / dead["previous_30_days_units"] * 100, np.nan)
dead["status"] = np.select(
    [dead["last_30_days_units"] == 0, (dead["last_30_days_units"] <= 2) & (dead["estimated_stock_value"] > 0)],
    ["No recent sales", "Very slow moving"], default="Moving"
)

# ---------------- Pages ----------------
if page == "Executive Overview":
    st.markdown("<div class='hero'><div class='section-kicker'>Retail intelligence • Decision support</div><h1>VyapaarIQ 2.0</h1><p>Your business command centre — understand performance, spot risks and take smarter action.</p></div>", unsafe_allow_html=True)
    st.caption("DEMO DATA" if mode == "Demo grocery store" else "YOUR UPLOADED BUSINESS DATA")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total sales revenue", money(total_revenue))
    c2.metric("Gross profit", money(total_profit))
    c3.metric("Customers", f"{customers:,}")
    c4.metric("Gross margin", f"{margin:.1f}%")
    left, right = st.columns([1.5, 1])
    with left:
        st.subheader("Monthly revenue trend")
        st.plotly_chart(px.line(monthly, x="month", y="revenue", markers=True, labels={"month":"Month","revenue":"Revenue (₹)"}), width="stretch")
    with right:
        st.subheader("Sales by category")
        cat = data.groupby("category", as_index=False)["revenue"].sum()
        st.plotly_chart(px.pie(cat, names="category", values="revenue", hole=.5), width="stretch")
    st.subheader("Top products by gross profit")
    st.plotly_chart(px.bar(product.nlargest(8, "profit"), x="product", y="profit", color="profit",
                           labels={"profit":"Gross profit (₹)"}), width="stretch")
    st.caption(f"Sales data: {earliest_date.date()} to {latest_date.date()}. Gross profit excludes operating expenses.")

elif page == "Sales Analytics":
    st.title("Sales analytics")
    st.caption("Understand product, category and daily sales patterns.")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.bar(product.sort_values("revenue"), x="revenue", y="product", orientation="h",
                               title="Revenue by product"), width="stretch")
    with right:
        cat = data.groupby("category", as_index=False)["revenue"].sum()
        st.plotly_chart(px.treemap(cat, path=["category"], values="revenue", title="Category contribution"), width="stretch")
    daily_sales = data.groupby("date", as_index=False)["revenue"].sum()
    daily_sales["7-day average"] = daily_sales["revenue"].rolling(7, min_periods=1).mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily_sales.date, y=daily_sales.revenue, name="Daily revenue", opacity=.35))
    fig.add_trace(go.Scatter(x=daily_sales.date, y=daily_sales["7-day average"], name="7-day average"))
    fig.update_layout(title="Daily revenue and 7-day average", yaxis_title="Revenue (₹)")
    st.plotly_chart(fig, width="stretch")
    if "region" in data.columns:
        region = data.groupby("region", as_index=False)["revenue"].sum()
        st.plotly_chart(px.bar(region, x="region", y="revenue", title="Revenue by region"), width="stretch")

elif page == "Sales Forecast":
    st.title("Sales forecasting")
    st.caption("Random Forest model using historical monthly revenue. Forecasts are estimates, not guarantees.")
    ts = monthly[["month", "revenue"]].sort_values("month").reset_index(drop=True)
    if len(ts) < 10:
        st.warning("At least 10 months of data are recommended for this forecast.")
    else:
        ts["lag1"] = ts.revenue.shift(1)
        ts["lag2"] = ts.revenue.shift(2)
        ts["lag3"] = ts.revenue.shift(3)
        ts["month_num"] = ts.month.dt.month
        ts["trend"] = np.arange(len(ts))
        features = ["lag1", "lag2", "lag3", "month_num", "trend"]
        supervised = ts.dropna().reset_index(drop=True)
        test_n = min(4, max(2, len(supervised)//5))
        train, test = supervised.iloc[:-test_n], supervised.iloc[-test_n:]
        model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42)
        model.fit(train[features], train["revenue"])
        pred = model.predict(test[features])
        m1, m2 = st.columns(2)
        m1.metric("Holdout MAE", money(mean_absolute_error(test.revenue, pred)))
        m2.metric("Holdout RMSE", money(np.sqrt(mean_squared_error(test.revenue, pred))))
        st.plotly_chart(px.line(pd.DataFrame({"month":test.month, "Actual":test.revenue, "Predicted":pred}).melt("month"),
                                x="month", y="value", color="variable", markers=True, title="Actual vs predicted (holdout)"), width="stretch")
        final_model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42)
        final_model.fit(supervised[features], supervised["revenue"])
        history = list(ts.revenue)
        future_rows = []
        last_month = ts.month.iloc[-1]
        for step in range(1, 4):
            next_month = last_month + pd.DateOffset(months=step)
            row = pd.DataFrame([{"lag1":history[-1], "lag2":history[-2], "lag3":history[-3],
                                 "month_num":next_month.month, "trend":len(ts)+step-1}])
            forecast = max(0, float(final_model.predict(row[features])[0]))
            future_rows.append({"month":next_month, "Forecast revenue":forecast})
            history.append(forecast)
        future = pd.DataFrame(future_rows)
        st.subheader("Next three months")
        st.plotly_chart(px.bar(future, x="month", y="Forecast revenue", text_auto=".2s"), width="stretch")

elif page == "Dead Stock Detector":
    st.title("Dead stock & trapped money detector")
    st.caption("Highlights products with very low recent sales and estimates the value of stock that may be sitting idle.")
    st.info("Stock quantities are demo estimates unless you edit them in Smart Inventory Planner. Verify physical stock before acting.")
    st.metric("Estimated stock value across products", money(dead.estimated_stock_value.sum()))
    flagged = dead[dead.status != "Moving"].sort_values("estimated_stock_value", ascending=False)
    a, b = st.columns(2)
    a.metric("Slow / non-moving products", len(flagged))
    b.metric("Estimated value in flagged stock", money(flagged.estimated_stock_value.sum()))
    st.plotly_chart(px.bar(dead.sort_values("estimated_stock_value", ascending=False), x="product",
                           y="estimated_stock_value", color="status", title="Estimated stock value by product"), width="stretch")
    st.subheader("Recommended actions")
    if flagged.empty:
        st.success("No products are currently flagged by this simple rule.")
    else:
        for _, row in flagged.iterrows():
            st.warning(f"**{row['product']} — {row['status']}**: only {int(row['last_30_days_units'])} units sold in the last 30 days. Consider a small bundle, targeted promotion or pausing the next purchase. Check expiry dates where relevant.")
    st.dataframe(dead[["product","last_30_days_units","previous_30_days_units","sales_change_pct","estimated_stock_value","status"]].round(1), width="stretch", hide_index=True)

elif page == "Smart Inventory Planner":
    st.title("Smart inventory planner")
    st.caption("Edit the stock and supplier lead-time values below. Reorder suggestions update from recent sales.")
    st.warning("In demo mode, starting stock is generated for illustration. Replace it with a physical stock count.")
    edited = st.data_editor(inventory, width="stretch", hide_index=True,
        column_config={
            "current_stock": st.column_config.NumberColumn("Current stock (units)", min_value=0, step=1),
            "lead_time_days": st.column_config.NumberColumn("Supplier lead time (days)", min_value=1, step=1),
            "minimum_stock": st.column_config.NumberColumn("Extra safety stock (units)", min_value=0, step=1)
        }, disabled=["product","category","unit_cost"], key="inventory_editor")
    inv = edited.copy()
    st.session_state["saved_inventory"] = inv.copy()
    recent_days = st.slider("Demand calculation period (days)", 14, 90, 30, 7)
    recent_window = data[data.date >= latest_date - pd.Timedelta(days=recent_days-1)]
    demand = recent_window.groupby("product", as_index=False)["quantity"].sum().rename(columns={"quantity":"units_sold"})
    plan = inv.merge(demand, on="product", how="left").fillna({"units_sold":0})
    plan["average_daily_demand"] = plan["units_sold"] / recent_days
    plan["reorder_point"] = np.ceil(plan["average_daily_demand"] * plan["lead_time_days"] + plan["minimum_stock"])
    plan["suggested_order"] = np.maximum(0, np.ceil(plan["reorder_point"] * 1.5 - plan["current_stock"]))
    plan["stock_cover_days"] = np.where(plan["average_daily_demand"] > 0, plan["current_stock"] / plan["average_daily_demand"], np.inf)
    plan["alert"] = np.select([plan.current_stock <= plan.reorder_point, plan.stock_cover_days > 60],
                              ["Reorder risk", "Possible overstock"], default="Healthy")
    x1, x2, x3 = st.columns(3)
    x1.metric("Products needing reorder", int((plan.alert == "Reorder risk").sum()))
    x2.metric("Suggested units to order", int(plan.suggested_order.sum()))
    x3.metric("Potential overstock products", int((plan.alert == "Possible overstock").sum()))
    st.plotly_chart(px.bar(plan, x="product", y=["current_stock","reorder_point"], barmode="group",
                           title="Current stock compared with reorder point"), width="stretch")
    st.dataframe(plan[["product","units_sold","average_daily_demand","current_stock","reorder_point","suggested_order","stock_cover_days","alert"]].round(1),
                 width="stretch", hide_index=True)
    st.caption("Reorder point = average daily demand × supplier lead time + safety stock. Suggested order targets 1.5× reorder point.")

elif page == "Cash Flow Risk Monitor":
    st.title("Cash flow risk monitor")
    st.caption("A simple short-term cash coverage check using sales history and the operating inputs in the sidebar.")
    st.info("This is a planning estimate, not a bank balance forecast. Enter realistic expenses, supplier dues and available cash in the sidebar.")
    recent_30 = data[data.date >= latest_date - pd.Timedelta(days=29)]
    avg_daily_revenue = recent_30.revenue.sum() / 30
    projected_30_day_sales = avg_daily_revenue * 30
    estimated_cogs = recent_30.cost.sum() / 30 * 30
    estimated_cash_after = cash_available + projected_30_day_sales - estimated_cogs - monthly_expenses - supplier_payments
    coverage = cash_available + projected_30_day_sales - estimated_cogs
    a,b,c = st.columns(3)
    a.metric("Cash available now", money(cash_available))
    b.metric("Estimated 30-day sales", money(projected_30_day_sales))
    c.metric("Estimated cash after listed outflows", money(estimated_cash_after))
    if estimated_cash_after < 0:
        st.error("HIGH CASH-FLOW RISK: estimated cash may not cover the listed costs and payments.")
        st.write("Actions: contact suppliers early about payment timing, delay non-essential purchases, follow up overdue customer payments and review slow-moving stock.")
    elif estimated_cash_after < monthly_expenses * .25:
        st.warning("CAUTION: the estimated remaining cash buffer is low.")
        st.write("Actions: protect essential cash, monitor daily collections and avoid tying additional money up in slow-moving inventory.")
    else:
        st.success("The simple estimate shows a positive cash buffer. Continue monitoring actual collections and payment dates.")
    components = pd.DataFrame({"Item":["Cash available","Projected sales","Estimated product cost","Operating expenses","Supplier payments"],
                               "Amount":[cash_available, projected_30_day_sales, -estimated_cogs, -monthly_expenses, -supplier_payments]})
    st.plotly_chart(px.bar(components, x="Item", y="Amount", title="Estimated 30-day cash movement", color="Amount"), width="stretch")
    st.caption("Assumption: projected sales use the latest 30-day average. Sales are not necessarily collected immediately; actual credit terms and payment dates are not modelled.")

elif page == "Pricing & Profit Simulator":
    st.title("Pricing & profit simulator")
    st.caption("Test a price change before applying it in the shop. This is a scenario calculator, not a demand-elasticity model.")
    chosen = st.selectbox("Choose a product", product["product"].tolist())
    row = product[product["product"] == chosen].iloc[0]
    p1, p2, p3 = st.columns(3)
    p1.metric("Current selling price", money(row["unit_price"]))
    p2.metric("Unit purchase cost", money(row["unit_cost"]))
    p3.metric("Current unit margin", f"{((row['unit_price']-row['unit_cost'])/row['unit_price']*100) if row['unit_price'] else 0:.1f}%")
    change = st.slider("Test selling price change (%)", -30, 30, 5, 1)
    new_price = row.unit_price * (1 + change/100)
    units = st.number_input("Expected units sold in the scenario", min_value=0, value=int(max(row.units,1)), step=1)
    current_profit = (row.unit_price - row.unit_cost) * units
    scenario_profit = (new_price - row.unit_cost) * units
    d1,d2,d3 = st.columns(3)
    d1.metric("New selling price", money(new_price))
    d2.metric("Scenario gross profit", money(scenario_profit))
    d3.metric("Profit difference", money(scenario_profit-current_profit), delta=money(scenario_profit-current_profit))
    compare = pd.DataFrame({"Scenario":["Current price","Test price"],"Gross profit":[current_profit,scenario_profit]})
    st.plotly_chart(px.bar(compare, x="Scenario", y="Gross profit", title="Gross profit comparison"), width="stretch")
    if new_price < row.unit_cost:
        st.error("Warning: this test price is below the recorded unit cost.")
    elif scenario_profit > current_profit:
        st.success("At the same sales volume, this price produces more gross profit. Check whether customers would still buy the same quantity.")
    else:
        st.warning("At the same sales volume, this price reduces gross profit. A discount may still make sense if it increases sales volume enough.")
    st.caption("The simulator holds quantity constant. It does not predict how customers will respond to a price change.")

elif page == "AI Risk & Action Engine":
    st.markdown("<div class='hero'><div class='section-kicker'>Early warning system</div><h1>AI Risk & Action Engine</h1><p>Spot business risks early. Understand the evidence. Decide what to do next.</p></div>", unsafe_allow_html=True)
    st.caption("Transparent, explainable rules check sales, stock and cash indicators and prioritise suggested actions.")
    risks = []
    flagged_dead = dead[dead.status != "Moving"]
    if len(flagged_dead):
        risks.append(("Dead / slow stock", "warning", f"{len(flagged_dead)} product(s) have very low recent sales. Estimated flagged stock value: {money(flagged_dead.estimated_stock_value.sum())}.", "Pause replenishment for flagged products and test bundles or targeted promotions."))
    recent_window = data[data.date >= latest_date - pd.Timedelta(days=29)]
    demand_now = recent_window.groupby("product")["quantity"].sum()
    plan = inventory.copy()
    plan["units_sold_30d"] = plan["product"].map(demand_now).fillna(0)
    plan["daily_demand"] = plan.units_sold_30d / 30
    plan["reorder_point"] = np.ceil(plan.daily_demand * plan.lead_time_days + plan.minimum_stock)
    low_stock = plan[plan.current_stock <= plan.reorder_point]
    if len(low_stock):
        risks.append(("Stockout risk", "warning", f"{len(low_stock)} product(s) are at or below their estimated reorder point.", "Verify physical stock and contact suppliers for the products with the highest recent demand."))
    if margin < 15:
        risks.append(("Low gross margin", "warning", f"Overall gross margin is {margin:.1f}%, below the 15% prototype alert threshold.", "Review supplier costs, selling prices and discount levels product by product."))
    recent_sales = recent_window.revenue.sum()
    recent_cost = recent_window.cost.sum()
    cash_est = cash_available + recent_sales - recent_cost - monthly_expenses - supplier_payments
    if cash_est < 0:
        risks.append(("Cash shortage warning", "error", f"Estimated cash after listed 30-day outflows is {money(cash_est)}.", "Prioritise collections, discuss supplier payment timing and postpone non-essential purchases."))
    elif cash_est < monthly_expenses * .25:
        risks.append(("Low cash buffer", "warning", f"Estimated remaining cash buffer is {money(cash_est)}.", "Monitor collections daily and avoid unnecessary inventory purchases."))
    if not risks:
        risks.append(("No major rule-based alert", "success", "The current indicators did not cross the prototype alert thresholds.", "Continue checking stock counts, expenses and sales data regularly."))
    for title, level, evidence, action in risks:
        if level == "error":
            st.error(f"**{title}**\n\n{evidence}\n\n**Suggested action:** {action}")
        elif level == "warning":
            st.warning(f"**{title}**\n\n{evidence}\n\n**Suggested action:** {action}")
        else:
            st.success(f"**{title}**\n\n{evidence}\n\n**Suggested action:** {action}")
    st.caption("Despite the product name, this prototype engine uses explainable rules and calculations, not a generative AI model. Alerts depend on the accuracy of uploaded sales and user-entered business inputs.")

elif page == "Customer Insights":
    st.title("Customer insights")
    customer = data.groupby("customer_id", as_index=False).agg(
        revenue=("revenue","sum"), transactions=("date","count"), units=("quantity","sum"), last_purchase=("date","max"))
    customer["days_since_purchase"] = (latest_date - customer.last_purchase).dt.days
    customer["segment"] = np.select(
        [(customer.revenue >= customer.revenue.quantile(.75)) & (customer.transactions >= customer.transactions.median()),
         customer.days_since_purchase <= 30],
        ["High value", "Recently active"], default="Needs engagement")
    a,b,c = st.columns(3)
    a.metric("Unique customers", f"{customers:,}")
    b.metric("Average customer revenue", money(customer.revenue.mean()))
    c.metric("Customers needing engagement", int((customer.segment == "Needs engagement").sum()))
    left,right = st.columns(2)
    with left:
        seg = customer.groupby("segment", as_index=False).size()
        st.plotly_chart(px.pie(seg, names="segment", values="size", hole=.5, title="Customer segments"), width="stretch")
    with right:
        st.plotly_chart(px.scatter(customer, x="transactions", y="revenue", color="segment",
                                   size="units", title="Customer value vs transaction frequency"), width="stretch")
    st.dataframe(customer.sort_values("revenue", ascending=False).head(15), width="stretch", hide_index=True)

elif page == "Profit Analytics":
    st.title("Profit analytics")
    a,b,c = st.columns(3)
    a.metric("Gross profit", money(total_profit))
    b.metric("Gross margin", f"{margin:.1f}%")
    c.metric("Gross profit per unit", money(total_profit / total_units if total_units else 0))
    left,right = st.columns(2)
    with left:
        st.plotly_chart(px.bar(product.sort_values("profit"), x="profit", y="product", orientation="h",
                               title="Gross profit by product", color="profit", color_continuous_scale="RdYlGn"), width="stretch")
    with right:
        cat = data.groupby("category", as_index=False).agg(revenue=("revenue","sum"), cost=("cost","sum"))
        long_cat = cat.melt("category", var_name="type", value_name="amount")
        st.plotly_chart(px.bar(long_cat, x="category", y="amount", color="type", barmode="group",
                               title="Revenue vs product cost"), width="stretch")
    st.caption("Gross profit = sales revenue minus product cost. It does not include rent, salaries, utilities, taxes or other overheads.")

st.divider()
st.caption("VyapaarIQ 2.0 • Prototype for grocery and small retail MSMEs • Demo values must be replaced with verified business data before operational decisions.")
