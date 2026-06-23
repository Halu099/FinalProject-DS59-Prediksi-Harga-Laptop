import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "laptop_price.csv")

st.set_page_config(
    page_title="Big Bang Laptop Sales — Smart Laptop Price Predictor",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Enter Komputer Inspired CSS ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Top Header Bar */
.topbar {
    background: linear-gradient(90deg, #0056b3 0%, #007bff 100%);
    padding: 1rem 2rem;
    border-radius: 0.5rem;
    color: white;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 12px rgba(0,0,0,0.12);
}
.topbar h1 { font-size: 1.8rem; font-weight: 700; margin: 0; letter-spacing: -0.3px; }
.topbar p { font-size: 0.95rem; opacity: 0.92; margin: 0.2rem 0 0 0; }

/* Price Tag - Orange like Enter Komputer */
.price-box {
    background: #fff;
    border: 2px solid #ff6600;
    border-radius: 0.75rem;
    padding: 1.5rem 2rem;
    text-align: center;
    box-shadow: 0 4px 15px rgba(255,102,0,0.12);
    margin-bottom: 1.5rem;
}
.price-tag {
    font-size: 2.8rem;
    font-weight: 700;
    color: #ff6600;
    line-height: 1.1;
}
.price-sub {
    font-size: 0.9rem;
    color: #666;
    margin-top: 0.4rem;
}

/* Product Cards */
.prod-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 0.6rem;
    padding: 1rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    transition: all 0.2s ease;
    height: 100%;
}
.prod-card:hover {
    border-color: #007bff;
    box-shadow: 0 6px 18px rgba(0,123,255,0.15);
    transform: translateY(-3px);
}
.prod-card .brand {
    font-size: 0.75rem;
    font-weight: 600;
    color: #007bff;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.prod-card .prod-name {
    font-size: 1rem;
    font-weight: 700;
    color: #1a202c;
    margin: 0.2rem 0 0.5rem 0;
    line-height: 1.3;
}
.prod-card .specs {
    font-size: 0.82rem;
    color: #4a5568;
    line-height: 1.5;
}
.prod-card .price {
    font-size: 1.1rem;
    font-weight: 700;
    color: #ff6600;
    margin-top: 0.5rem;
}

/* Selling Points */
.selling-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-top: 4px solid #007bff;
    border-radius: 0.5rem;
    padding: 1rem;
    box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    height: 100%;
}
.selling-card h4 { margin: 0 0 0.3rem 0; font-size: 0.95rem; color: #1a202c; font-weight: 600; }
.selling-card p { margin: 0; font-size: 0.85rem; color: #4a5568; }

/* Insight Box */
.insight-box {
    background: #fffbeb;
    border-left: 4px solid #f59e0b;
    border-radius: 0.4rem;
    padding: 1rem 1.2rem;
    margin-top: 1rem;
}
.insight-box h4 { margin: 0 0 0.3rem 0; color: #92400e; font-size: 0.95rem; font-weight: 600; }
.insight-box p { margin: 0; color: #92400e; font-size: 0.9rem; }

/* Section Titles */
.section-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #1a202c;
    margin: 1.5rem 0 0.8rem 0;
    padding-bottom: 0.3rem;
    border-bottom: 2px solid #007bff;
    display: inline-block;
}

/* Tagline */
.tagline-box {
    background: #f0f7ff;
    border-radius: 0.5rem;
    padding: 1rem 1.5rem;
    text-align: center;
    margin-bottom: 1.5rem;
    border: 1px solid #bfdbfe;
}
.tagline-text {
    font-size: 1.1rem;
    font-weight: 600;
    color: #0056b3;
    margin: 0;
}

/* Buttons */
.stButton>button {
    background-color: #007bff !important;
    color: white !important;
    font-weight: 600 !important;
    border-radius: 0.4rem !important;
}
.stButton>button:hover {
    background-color: #0056b3 !important;
}

/* Sidebar headers */
.css-1lcbmhc { color: #0056b3; }
</style>
""", unsafe_allow_html=True)

# ── Exchange Rates ───────────────────────────────────────────────────────────
RATES = {"EUR": 1.0, "USD": 1.08, "GBP": 0.85, "IDR": 17500.0}
SYMBOLS = {"EUR": "€", "USD": "$", "GBP": "£", "IDR": "Rp"}

# ── Loaders ──────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_bundle():
    path = os.path.join(BASE_DIR, "laptop_price_model.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)

@st.cache_data
def load_raw_data():
    if not os.path.exists(CSV_PATH):
        return pd.DataFrame()
    df = pd.read_csv(CSV_PATH, encoding='latin1')
    df['Ram_num'] = df['Ram'].str.replace('GB', '', regex=False).astype(int)
    df['Weight_num'] = df['Weight'].str.replace('kg', '', regex=False).astype(float)
    return df

def prepare_input_for_prediction(input_dict, bundle):
    sample = pd.DataFrame([input_dict])
    sample_encoded = pd.get_dummies(
        sample,
        columns=bundle['cat_cols'],
        drop_first=bundle['encoding']['drop_first']
    )
    sample_encoded = sample_encoded.reindex(columns=bundle['feature_names'], fill_value=0)
    sample_scaled = bundle['scaler'].transform(sample_encoded)
    return sample_scaled

# ── Selling Points Generator ─────────────────────────────────────────────────
def generate_selling_points(inp):
    points = []
    ram = inp['Ram']
    if ram >= 32:
        points.append(("🚀 Pro-Grade Memory", "32GB+ RAM handles heavy multitasking, VMs, and creative suites with ease."))
    elif ram >= 16:
        points.append(("⚡ Power Multitasking", "16GB RAM lets you run dozens of browser tabs and apps without slowdown."))
    elif ram >= 8:
        points.append(("💼 Everyday Performance", "8GB RAM is the sweet spot for work, study, and entertainment."))
    if inp['Has_SSD']:
        points.append(("💨 Lightning-Fast Storage", "SSD storage means near-instant boot-ups and rapid file access."))
    if inp['Has_HDD']:
        points.append(("📦 Massive Capacity", "HDD provides abundant room for your growing media and document library."))
    if inp['Weight'] < 1.5:
        points.append(("🪶 Ultra-Portable", f"At just {inp['Weight']} kg, slip it into any bag and work from anywhere."))
    elif inp['Weight'] < 2.0:
        points.append(("🎒 Commuter-Friendly", f"{inp['Weight']} kg strikes a great balance between screen size and portability."))
    if inp['Touchscreen']:
        points.append(("👆 Touch-Enabled", "A responsive touchscreen adds a new dimension to creativity and navigation."))
    px = inp['Total_Pixels']
    if px >= 3840000:
        points.append(("🖼️ Stunning Display", f"Ultra-high resolution ({px:,} pixels) brings visuals to life in vivid detail."))
    elif px >= 2073600:
        points.append(("🎬 Full HD Clarity", f"Crisp {px:,} pixel display perfect for streaming and productivity."))
    typename = inp['TypeName']
    if typename == 'Gaming':
        points.append(("🎮 Gaming Ready", "Engineered for high frame rates and immersive gameplay sessions."))
    elif typename == 'Ultrabook':
        points.append(("✨ Premium & Slim", "An ultrabook combines elegance, speed, and all-day battery life."))
    elif typename == 'Workstation':
        points.append(("🛠️ Workstation Power", "Built for CAD, rendering, data science, and professional workflows."))
    elif typename == '2 in 1 Convertible':
        points.append(("🔄 Versatile 2-in-1", "Laptop when you need it, tablet when you want it — ultimate flexibility."))
    if inp['Gpu_Brand'] == 'Nvidia':
        points.append(("🎨 Dedicated Graphics", "Nvidia GPU accelerates gaming, video editing, and AI tasks."))
    if inp['Company'] == 'Apple':
        points.append(("🍎 Apple Ecosystem", "Seamless integration with iPhone, iPad, and seamless macOS experience."))
    return points[:6]

# ── Business Recommendation ──────────────────────────────────────────────────
def business_recommendation(pred_eur, inp, df_raw):
    lines = []
    median_price = df_raw['Price_euros'].median()
    if pred_eur < median_price * 0.8:
        lines.append("This configuration is priced **below the market median** — excellent value for budget-conscious buyers.")
    elif pred_eur > median_price * 1.3:
        lines.append("This is a **premium-tier configuration**. Ensure the unique specs (RAM, GPU, display) justify the higher investment.")
    else:
        lines.append("This configuration sits in the **sweet spot** of the market — balanced specs for the price.")
    if inp['TypeName'] == 'Gaming' and not inp['Has_SSD']:
        lines.append("⚠️ **Tip:** Gaming laptops benefit enormously from SSD storage. Consider upgrading for faster load times.")
    if inp['Ram'] < 8 and inp['TypeName'] in ['Workstation', 'Gaming']:
        lines.append("⚠️ **Tip:** For this category, 8GB+ RAM is strongly recommended to avoid performance bottlenecks.")
    if inp['Weight'] > 2.2 and inp['TypeName'] == 'Ultrabook':
        lines.append("⚠️ **Tip:** This weight is on the heavier side for an Ultrabook. Verify portability needs vs. performance trade-offs.")
    return "\n\n".join(lines)

# ── Similar Products Recommender ─────────────────────────────────────────────
def get_similar_products(pred_eur, inp, df_raw, n=3):
    if df_raw.empty:
        return pd.DataFrame()
    candidates = df_raw[df_raw['TypeName'] == inp['TypeName']].copy()
    if len(candidates) < n:
        candidates = df_raw.copy()
    price_low, price_high = pred_eur * 0.7, pred_eur * 1.3
    candidates = candidates[(candidates['Price_euros'] >= price_low) & (candidates['Price_euros'] <= price_high)]
    ram_target = inp['Ram']
    candidates = candidates[(candidates['Ram_num'] >= ram_target - 4) & (candidates['Ram_num'] <= ram_target + 4)]
    if len(candidates) < n:
        candidates = df_raw[(df_raw['Price_euros'] >= price_low) & (df_raw['Price_euros'] <= price_high)].copy()
    if len(candidates) == 0:
        return pd.DataFrame()
    candidates['price_diff'] = (candidates['Price_euros'] - pred_eur).abs()
    return candidates.sort_values('price_diff').head(n)

# ── Formatting ───────────────────────────────────────────────────────────────
def format_price(value, currency):
    sym = SYMBOLS[currency]
    if currency == "IDR":
        return f"{sym} {value:,.0f}".replace(",", ".")
    return f"{sym}{value:,.2f}"

# ── MAIN APP ─────────────────────────────────────────────────────────────────
bundle = load_model_bundle()
df_raw = load_raw_data()

if bundle is None:
    st.error("Model file `laptop_price_model.pkl` not found. Please run the training script first.")
    st.stop()

category_options = bundle['category_options']

# ── Top Header Bar ───────────────────────────────────────────────────────────
st.markdown("""
    <div class="topbar">
        <h1>💻 Big Bang Laptop Sales</h1>
        <p>Your Trusted Laptop Store — Fair Prices Backed by Machine Learning</p>
    </div>
""", unsafe_allow_html=True)

# ── Sidebar: Product Configurator ────────────────────────────────────────────
st.sidebar.markdown("## 🛒 Configure Your Laptop")
st.sidebar.caption("Select specs and click **Predict Price**.")

# Company selection
company_list = sorted(category_options.get('Company', []))
company = st.sidebar.selectbox("🏢 Manufacturer", company_list, index=0)

# Dynamic Product dropdown based on Company
product_list = sorted(df_raw[df_raw['Company'] == company]['Product'].dropna().unique().tolist()) if not df_raw.empty else []
product = st.sidebar.selectbox("📦 Product Line", product_list, index=0 if product_list else None)

type_name = st.sidebar.selectbox("📂 Category", sorted(category_options.get('TypeName', [])))
cpu_brand = st.sidebar.selectbox("⚙️ Processor Brand", sorted(category_options.get('Cpu_Brand', [])))
gpu_brand = st.sidebar.selectbox("🎮 Graphics Brand", sorted(category_options.get('Gpu_Brand', [])))
ram = st.sidebar.selectbox("💾 RAM (GB)", [2, 4, 6, 8, 12, 16, 24, 32, 64], index=3)
opsys = st.sidebar.selectbox("🖥️ Operating System", sorted(category_options.get('OpSys', [])))

st.sidebar.markdown("---")
st.sidebar.markdown("**📐 Display & Build**")
inches = st.sidebar.slider("Screen Size (inches)", min_value=10.1, max_value=18.4, value=15.6, step=0.1)
weight = st.sidebar.number_input("Weight (kg)", min_value=0.5, max_value=5.0, value=1.8, step=0.01)
total_pixels = st.sidebar.number_input(
    "Total Pixels (Width × Height)", min_value=500000, max_value=10000000, value=2073600, step=10000,
    help="e.g. 1920×1080 = 2,073,600"
)
touchscreen = st.sidebar.checkbox("Touchscreen Display", value=False)

st.sidebar.markdown("---")
st.sidebar.markdown("**💿 Storage**")
has_ssd = st.sidebar.checkbox("Solid State Drive (SSD)", value=True)
has_hdd = st.sidebar.checkbox("Hard Disk Drive (HDD)", value=False)
has_hybrid = st.sidebar.checkbox("Hybrid Storage", value=False)
has_flash = st.sidebar.checkbox("Flash Storage", value=False)

st.sidebar.markdown("---")
predict_btn = st.sidebar.button("🔮 Predict Price", type="primary", use_container_width=True)

# ── Currency Selector ────────────────────────────────────────────────────────
col_curr_left, col_curr_right = st.columns([1, 3])
with col_curr_left:
    st.markdown("<div class='section-title'>💱 Currency</div>", unsafe_allow_html=True)
with col_curr_right:
    selected_currency = st.selectbox(
        "Display price in:", options=["EUR", "IDR", "USD", "GBP"], index=0, label_visibility="collapsed"
    )

# ── Prediction & Results ─────────────────────────────────────────────────────
if predict_btn:
    if not product:
        st.error("Please select a valid Product Line for the chosen Manufacturer.")
        st.stop()

    input_dict = {
        'laptop_ID': 0,
        'Company': company,
        'Product': product,
        'TypeName': type_name,
        'Inches': inches,
        'Ram': ram,
        'OpSys': opsys,
        'Weight': weight,
        'Cpu_Brand': cpu_brand,
        'Gpu_Brand': gpu_brand,
        'Has_SSD': int(has_ssd),
        'Has_HDD': int(has_hdd),
        'Has_Hybrid': int(has_hybrid),
        'Has_Flash': int(has_flash),
        'Total_Pixels': total_pixels,
        'Touchscreen': int(touchscreen),
    }

    with st.spinner("Analyzing market data & computing prediction..."):
        prepared = prepare_input_for_prediction(input_dict, bundle)
        pred_eur = float(bundle['model'].predict(prepared)[0])

    rate = RATES[selected_currency]
    pred_converted = pred_eur * rate

    # ── Promotional Tagline ────────────────────────────────────────────────
    taglines = {
        'Gaming': "🔥 Dominate the battlefield. Engineered for victory.",
        'Ultrabook': "✨ Elegance meets endurance. Work smarter, not harder.",
        'Workstation': "🛠️ Uncompromising power for creators and professionals.",
        'Notebook': "💼 Your everyday companion. Reliable, versatile, ready.",
        'Netbook': "🪶 Ultra-light. Ultra-affordable. Always connected.",
        '2 in 1 Convertible': "🔄 One device. Infinite possibilities.",
    }
    tagline = taglines.get(type_name, "The perfect balance of performance and value.")
    st.markdown(f'<div class="tagline-box"><p class="tagline-text">{tagline}</p></div>', unsafe_allow_html=True)

    # ── Big Price Display ──────────────────────────────────────────────────
    st.markdown(f"""
        <div class="price-box">
            <div class="price-tag">{format_price(pred_converted, selected_currency)}</div>
            <div class="price-sub">Estimated Market Price &nbsp;|&nbsp; {SYMBOLS['EUR']}{pred_eur:,.2f} EUR</div>
        </div>
    """, unsafe_allow_html=True)

    # ── Selling Points ─────────────────────────────────────────────────────
    st.markdown("<div class='section-title'>🏷️ Why You'll Love It</div>", unsafe_allow_html=True)
    selling_points = generate_selling_points(input_dict)
    cols = st.columns(min(len(selling_points), 3))
    for idx, (title, desc) in enumerate(selling_points):
        with cols[idx % 3]:
            st.markdown(f"""
                <div class="selling-card">
                    <h4>{title}</h4>
                    <p>{desc}</p>
                </div>
            """, unsafe_allow_html=True)
            st.write("")

    # ── Business Recommendation ────────────────────────────────────────────
    st.markdown("<div class='section-title'>🎯 Business Insight</div>", unsafe_allow_html=True)
    rec_text = business_recommendation(pred_eur, input_dict, df_raw)
    st.markdown(f"""
        <div class="insight-box">
            <h4>📊 Market Analysis</h4>
            <p>{rec_text}</p>
        </div>
    """, unsafe_allow_html=True)

    # ── Specs Summary ──────────────────────────────────────────────────────
    st.markdown("<div class='section-title'>📋 Your Configuration</div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Brand", company)
        st.metric("Category", type_name)
    with c2:
        st.metric("RAM", f"{ram} GB")
        storage_list = [s for s, flag in [("SSD", has_ssd), ("HDD", has_hdd), ("Hybrid", has_hybrid), ("Flash", has_flash)] if flag]
        st.metric("Storage", ", ".join(storage_list) if storage_list else "None")
    with c3:
        st.metric("Screen", f'{inches}"')
        st.metric("Weight", f"{weight} kg")
    with c4:
        st.metric("Processor", cpu_brand)
        st.metric("Graphics", gpu_brand)

    # ── Similar Products ───────────────────────────────────────────────────
    st.markdown("<div class='section-title'>🔍 Customers Also Considered</div>", unsafe_allow_html=True)
    similar = get_similar_products(pred_eur, input_dict, df_raw, n=3)
    if not similar.empty:
        sim_cols = st.columns(len(similar))
        for idx, (_, row) in enumerate(similar.iterrows()):
            with sim_cols[idx]:
                st.markdown(f"""
                    <div class="prod-card">
                        <div class="brand">{row['Company']}</div>
                        <div class="prod-name">{row['Product']}</div>
                        <div class="specs">
                            {row['TypeName']} &bull; {row['Ram']} RAM &bull; {row['Inches']}" &bull; {row['Weight']}<br>
                            {row['Cpu'][:28]}{'...' if len(row['Cpu'])>28 else ''} &bull; {row['Gpu'][:28]}{'...' if len(row['Gpu'])>28 else ''}
                        </div>
                        <div class="price">{SYMBOLS['EUR']}{row['Price_euros']:,.2f}</div>
                    </div>
                """, unsafe_allow_html=True)
    else:
        st.info("No similar products found in the current dataset range. Try adjusting your specs.")

    # ── Model Metrics (collapsible) ────────────────────────────────────────
    with st.expander("📈 Model Performance & Details"):
        metrics = bundle.get('metrics', {})
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("MAE", f"€{metrics.get('MAE', 'N/A')}")
        with m2:
            st.metric("RMSE", f"€{metrics.get('RMSE', 'N/A')}")
        with m3:
            r2 = metrics.get('R2', 0)
            st.metric("R² Score", f"{r2:.4f}" if isinstance(r2, (int, float)) else "N/A")
        m4, m5 = st.columns(2)
        with m4:
            st.metric("CV RMSE (Mean)", f"€{metrics.get('CV_RMSE_mean', 'N/A')}")
        with m5:
            cv_r2 = metrics.get('CV_R2_mean', 0)
            st.metric("CV R² (Mean)", f"{cv_r2:.4f}" if isinstance(cv_r2, (int, float)) else "N/A")
        st.info(f"**Model:** {bundle.get('model_name', 'Unknown')} | **Features:** {len(bundle.get('feature_names', []))} | **Encoding:** pd.get_dummies (drop_first={bundle['encoding']['drop_first']})")

else:
    # ── Empty State ────────────────────────────────────────────────────────
    st.info("👈 **Configure your laptop** in the sidebar and click **Predict Price** to see the results.")
    st.markdown("""
        <div style="text-align:center; margin-top:3rem; color:#888;">
            <p style="font-size:1.2rem;">✨ Welcome to <strong>Big Bang Laptop Sales</strong> ✨</p>
            <p>Select your ideal laptop specs and our Extra Trees model will estimate the fair market price,<br>
            highlight the selling points, and recommend similar products from our catalog.</p>
        </div>
    """, unsafe_allow_html=True)

# ── About This Project ───────────────────────────────────────────────────────
with st.expander("ℹ️ About This Project"):
    st.markdown("""
    **Digital Skola DS59 - Big Bang Final Project**

    This laptop price prediction model was built as part of the Digital Skola Data Science bootcamp.

    **Dataset:** [Laptop Price - Kaggle](https://www.kaggle.com/datasets/muhammetvarl/laptop-price)
    - 1,303 laptop entries with 13 features
    - Target: Price in Euros (€174 - €6,099)

    **Approach:**
    - Feature engineering (CPU/GPU brands, storage types, screen resolution)
    - Outlier removal using 3×IQR method
    - One-hot encoding for categorical features
    - Extra Trees Regressor with hyperparameter tuning evaluation

    **Team:**
    1. Fitria Novananda - Coordination + Slides
    2. Rivaldo Haryono - EDA & Visualization
    3. Rafael Wiliam Tan & Efraim Imanuel Parasak - Preprocessing & Model Training
    4. Nastiti Yuanti - Model Evaluation & Documentation
    5. Morteza Ali - Streamlit Deployment
    """)

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Digital Skola DS59 — Big Bang Final Project | Built with Streamlit & Scikit-Learn")
