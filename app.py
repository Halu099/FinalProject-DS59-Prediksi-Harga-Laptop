import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "laptop_price.csv")

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LaptopHunt — Smart Laptop Price Predictor",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for website-like feel ─────────────────────────────────────────
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .hero {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2.5rem 2rem;
        border-radius: 1rem;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px rgba(0,0,0,0.15);
    }
    .hero h1 { font-size: 2.8rem; font-weight: 700; margin-bottom: 0.5rem; letter-spacing: -0.5px; }
    .hero p { font-size: 1.2rem; opacity: 0.95; margin: 0; }
    .price-box {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 1rem;
        padding: 2rem;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        margin-bottom: 1.5rem;
    }
    .price-tag { font-size: 3.2rem; font-weight: 700; color: #1a1a2e; line-height: 1.1; }
    .price-sub { font-size: 1rem; color: #555; margin-top: 0.5rem; }
    .selling-card {
        background: #ffffff;
        border-left: 5px solid #667eea;
        border-radius: 0.5rem;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        height: 100%;
    }
    .selling-card h4 { margin: 0 0 0.3rem 0; font-size: 1rem; color: #333; }
    .selling-card p { margin: 0; font-size: 0.9rem; color: #666; }
    .rec-card {
        background: #ffffff;
        border: 1px solid #e1e4e8;
        border-radius: 0.75rem;
        padding: 1.2rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        height: 100%;
    }
    .rec-card:hover { transform: translateY(-4px); box-shadow: 0 8px 20px rgba(0,0,0,0.1); }
    .rec-card .brand { font-size: 0.8rem; font-weight: 600; color: #667eea; text-transform: uppercase; letter-spacing: 0.5px; }
    .rec-card .prod { font-size: 1.1rem; font-weight: 700; color: #1a1a2e; margin: 0.2rem 0 0.6rem 0; }
    .rec-card .specs { font-size: 0.85rem; color: #555; line-height: 1.5; }
    .rec-card .price { font-size: 1.1rem; font-weight: 700; color: #2d6a4f; margin-top: 0.5rem; }
    .insight-box {
        background: #fffbe6;
        border-left: 5px solid #f4c430;
        border-radius: 0.5rem;
        padding: 1.2rem;
        margin-top: 1rem;
    }
    .insight-box h4 { margin: 0 0 0.4rem 0; color: #856404; }
    .insight-box p { margin: 0; color: #856404; font-size: 0.95rem; }
    .metric-badge {
        display: inline-block;
        background: #e8f5e9;
        color: #2e7d32;
        padding: 0.3rem 0.7rem;
        border-radius: 1rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .section-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #1a1a2e;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.4rem;
        border-bottom: 2px solid #667eea;
        display: inline-block;
    }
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

@st.cache_data
def load_product_mapping():
    df = load_raw_data()
    if df.empty:
        return {}
    mapping = {}
    for company in sorted(df['Company'].dropna().unique()):
        products = sorted(df[df['Company'] == company]['Product'].dropna().unique().tolist())
        mapping[company] = products
    return mapping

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
product_mapping = load_product_mapping()
df_raw = load_raw_data()

if bundle is None:
    st.error("Model file `laptop_price_model.pkl` not found. Please run the training script first.")
    st.stop()

# ── Hero Banner ──────────────────────────────────────────────────────────────
st.markdown("""
    <div class="hero">
        <h1>💻 LaptopHunt</h1>
        <p>Find Your Perfect Laptop at the Right Price — Backed by Machine Learning</p>
    </div>
""", unsafe_allow_html=True)

# ── Sidebar: Laptop Configurator ─────────────────────────────────────────────
st.sidebar.markdown("## 🛠️ Build Your Laptop")
st.sidebar.caption("Configure specs below and click **Predict Price**.")

category_options = bundle['category_options']

with st.sidebar.expander("🏢 Brand & Identity", expanded=True):
    company = st.selectbox("Manufacturer", sorted(category_options.get('Company', [])), index=0)
    if product_mapping and company in product_mapping:
        product_options = product_mapping[company]
    else:
        product_options = []
    product = st.selectbox("Product Line", product_options, index=0 if product_options else None)
    type_name = st.selectbox("Category", sorted(category_options.get('TypeName', [])))

with st.sidebar.expander("⚙️ Core Specs", expanded=True):
    cpu_brand = st.selectbox("Processor Brand", sorted(category_options.get('Cpu_Brand', [])))
    gpu_brand = st.selectbox("Graphics Brand", sorted(category_options.get('Gpu_Brand', [])))
    ram = st.selectbox("RAM (GB)", [2, 4, 6, 8, 12, 16, 24, 32, 64], index=3)
    opsys = st.selectbox("Operating System", sorted(category_options.get('OpSys', [])))

with st.sidebar.expander("📐 Display & Portability", expanded=True):
    inches = st.slider("Screen Size (inches)", min_value=10.1, max_value=18.4, value=15.6, step=0.1)
    weight = st.number_input("Weight (kg)", min_value=0.5, max_value=5.0, value=1.8, step=0.01)
    total_pixels = st.number_input(
        "Total Pixels (Width × Height)", min_value=500000, max_value=10000000, value=2073600, step=10000,
        help="e.g. 1920×1080 = 2,073,600"
    )
    touchscreen = st.checkbox("Touchscreen Display", value=False)

with st.sidebar.expander("💾 Storage", expanded=True):
    has_ssd = st.checkbox("Solid State Drive (SSD)", value=True)
    has_hdd = st.checkbox("Hard Disk Drive (HDD)", value=False)
    has_hybrid = st.checkbox("Hybrid Storage", value=False)
    has_flash = st.checkbox("Flash Storage", value=False)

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

# ── Results Area ─────────────────────────────────────────────────────────────
if predict_btn:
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
        'Gaming': "Dominate the battlefield. Engineered for victory.",
        'Ultrabook': "Elegance meets endurance. Work smarter, not harder.",
        'Workstation': "Uncompromising power for creators and professionals.",
        'Notebook': "Your everyday companion. Reliable, versatile, ready.",
        'Netbook': "Ultra-light. Ultra-affordable. Always connected.",
        '2 in 1 Convertible': "One device. Infinite possibilities. Transform your workflow.",
    }
    tagline = taglines.get(type_name, "The perfect balance of performance and value.")
    st.markdown(f"<p style='text-align:center; color:#667eea; font-size:1.15rem; font-weight:600; margin-bottom:1.5rem;'>{tagline}</p>", unsafe_allow_html=True)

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
        st.metric("Storage", ", ".join([s for s, flag in [("SSD", has_ssd), ("HDD", has_hdd), ("Hybrid", has_hybrid), ("Flash", has_flash)] if flag]) or "None")
    with c3:
        st.metric("Screen", f'{inches}"')
        st.metric("Weight", f"{weight} kg")
    with c4:
        st.metric("Processor", cpu_brand)
        st.metric("Graphics", gpu_brand)

    # ── Similar Products ───────────────────────────────────────────────────
    st.markdown("<div class='section-title'>🔍 Shoppers Also Considered</div>", unsafe_allow_html=True)
    similar = get_similar_products(pred_eur, input_dict, df_raw, n=3)
    if not similar.empty:
        sim_cols = st.columns(len(similar))
        for idx, (_, row) in enumerate(similar.iterrows()):
            with sim_cols[idx]:
                st.markdown(f"""
                    <div class="rec-card">
                        <div class="brand">{row['Company']}</div>
                        <div class="prod">{row['Product']}</div>
                        <div class="specs">
                            {row['TypeName']} &bull; {row['Ram']} RAM &bull; {row['Inches']}" &bull; {row['Weight']}<br>
                            {row['Cpu'][:30]}{'...' if len(row['Cpu'])>30 else ''} &bull; {row['Gpu'][:30]}{'...' if len(row['Gpu'])>30 else ''}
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
            <p style="font-size:1.2rem;">✨ Welcome to <strong>LaptopHunt</strong> ✨</p>
            <p>Select your ideal laptop specs and our Gradient Boosting model will estimate the fair market price,<br>
            highlight the selling points, and recommend similar products from our catalog.</p>
        </div>
    """, unsafe_allow_html=True)

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Digital Skola DS59 — Big Bang Final Project | Built with Streamlit & Scikit-Learn")
