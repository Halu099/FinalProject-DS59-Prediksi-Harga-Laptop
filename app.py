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
    initial_sidebar_state="collapsed",
)

# ── AGRES.ID Inspired CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Header */
.header-bar {
    background: linear-gradient(90deg, #0d47a1 0%, #1976d2 100%);
    padding: 1rem 2rem;
    border-radius: 0 0 1rem 1rem;
    color: white;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 20px rgba(13,71,161,0.25);
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.header-bar .brand { font-size: 1.6rem; font-weight: 800; letter-spacing: -0.5px; }
.header-bar .tagline { font-size: 0.85rem; opacity: 0.9; font-weight: 400; }

/* Trust Badges Row */
.trust-row {
    display: flex;
    justify-content: center;
    gap: 1.5rem;
    margin-bottom: 1.5rem;
    flex-wrap: wrap;
}
.trust-badge {
    background: #e3f2fd;
    border: 1px solid #bbdefb;
    border-radius: 2rem;
    padding: 0.5rem 1.2rem;
    font-size: 0.85rem;
    font-weight: 600;
    color: #0d47a1;
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #1976d2 0%, #42a5f5 50%, #90caf9 100%);
    border-radius: 1rem;
    padding: 2.5rem 2rem;
    color: white;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 8px 30px rgba(25,118,210,0.2);
}
.hero-banner h1 { font-size: 2.2rem; font-weight: 800; margin-bottom: 0.5rem; }
.hero-banner p { font-size: 1.1rem; opacity: 0.95; margin: 0; font-weight: 500; }

/* Filter Panel */
.filter-panel {
    background: #ffffff;
    border: 1px solid #e0e0e0;
    border-radius: 1rem;
    padding: 1.5rem;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
    margin-bottom: 2rem;
}
.filter-panel h3 {
    font-size: 1.1rem;
    font-weight: 700;
    color: #0d47a1;
    margin: 0 0 1rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid #e3f2fd;
}

/* Price Box */
.price-box {
    background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
    border: 2px solid #ff9800;
    border-radius: 1rem;
    padding: 2rem;
    text-align: center;
    box-shadow: 0 6px 20px rgba(255,152,0,0.15);
    margin-bottom: 1.5rem;
}
.price-tag {
    font-size: 3rem;
    font-weight: 800;
    color: #e65100;
    line-height: 1;
}
.price-sub {
    font-size: 0.95rem;
    color: #bf360c;
    margin-top: 0.6rem;
    font-weight: 500;
}

/* Product Cards */
.prod-card {
    background: #ffffff;
    border: 1px solid #e0e0e0;
    border-radius: 0.75rem;
    padding: 1.2rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    transition: all 0.25s ease;
    height: 100%;
}
.prod-card:hover {
    border-color: #1976d2;
    box-shadow: 0 8px 24px rgba(25,118,210,0.12);
    transform: translateY(-4px);
}
.prod-card .brand {
    font-size: 0.75rem;
    font-weight: 700;
    color: #1976d2;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}
.prod-card .prod-name {
    font-size: 1.05rem;
    font-weight: 700;
    color: #212121;
    margin: 0.3rem 0 0.6rem 0;
    line-height: 1.3;
}
.prod-card .specs {
    font-size: 0.82rem;
    color: #616161;
    line-height: 1.6;
}
.prod-card .price {
    font-size: 1.15rem;
    font-weight: 800;
    color: #e65100;
    margin-top: 0.6rem;
}

/* Selling Points */
.selling-card {
    background: #ffffff;
    border: 1px solid #e0e0e0;
    border-top: 4px solid #1976d2;
    border-radius: 0.6rem;
    padding: 1.1rem;
    box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    height: 100%;
}
.selling-card h4 { margin: 0 0 0.3rem 0; font-size: 0.95rem; color: #1565c0; font-weight: 700; }
.selling-card p { margin: 0; font-size: 0.85rem; color: #424242; line-height: 1.5; }

/* Insight Box */
.insight-box {
    background: #fff8e1;
    border-left: 5px solid #ffc107;
    border-radius: 0.5rem;
    padding: 1.2rem;
    margin-top: 1rem;
}
.insight-box h4 { margin: 0 0 0.3rem 0; color: #f57f17; font-size: 1rem; font-weight: 700; }
.insight-box p { margin: 0; color: #5d4037; font-size: 0.92rem; line-height: 1.6; }

/* Section Titles */
.section-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #0d47a1;
    margin: 2rem 0 1rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 3px solid #1976d2;
    display: inline-block;
}

/* Tagline */
.tagline-box {
    background: #e3f2fd;
    border-radius: 0.75rem;
    padding: 1.2rem 1.5rem;
    text-align: center;
    margin-bottom: 1.5rem;
    border: 1px solid #bbdefb;
}
.tagline-text {
    font-size: 1.15rem;
    font-weight: 700;
    color: #0d47a1;
    margin: 0;
}

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg, #ff9800 0%, #f57c00 100%) !important;
    color: white !important;
    font-weight: 700 !important;
    border-radius: 0.6rem !important;
    border: none !important;
    box-shadow: 0 4px 12px rgba(255,152,0,0.3) !important;
    padding: 0.6rem 2rem !important;
}
.stButton>button:hover {
    background: linear-gradient(90deg, #f57c00 0%, #ef6c00 100%) !important;
    box-shadow: 0 6px 16px rgba(255,152,0,0.4) !important;
}

/* Configurator grid labels */
.cfg-label {
    font-size: 0.82rem;
    font-weight: 600;
    color: #424242;
    margin-bottom: 0.2rem;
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

# ── Session State Init for Dynamic Product Dropdown ──────────────────────────
if "prev_company" not in st.session_state:
    st.session_state.prev_company = None
if "selected_product" not in st.session_state:
    st.session_state.selected_product = None

# ── Header Bar ───────────────────────────────────────────────────────────────
st.markdown("""
    <div class="header-bar">
        <div>
            <div class="brand">💻 Big Bang Laptop Sales</div>
            <div class="tagline">Toko Laptop Terpercaya — Harga Adil dengan Machine Learning</div>
        </div>
    </div>
""", unsafe_allow_html=True)

# ── Trust Badges ─────────────────────────────────────────────────────────────
st.markdown("""
    <div class="trust-row">
        <div class="trust-badge">🛡️ Garansi 5 Hari Rusak</div>
        <div class="trust-badge">🚚 Gratis Ongkir Jabodetabek</div>
        <div class="trust-badge">💳 Cicilan 0%</div>
        <div class="trust-badge">🏷️ Diskon 4%</div>
        <div class="trust-badge">🤖 Prediksi Harga AI</div>
    </div>
""", unsafe_allow_html=True)

# ── Hero Banner ──────────────────────────────────────────────────────────────
st.markdown("""
    <div class="hero-banner">
        <h1>Cari Laptop Impianmu</h1>
        <p>Konfigurasi spesifikasi, prediksi harga pasar, dan temukan rekomendasi terbaik</p>
    </div>
""", unsafe_allow_html=True)

# ── Currency Selector (top right area) ───────────────────────────────────────
col_spacer, col_currency = st.columns([4, 1])
with col_currency:
    selected_currency = st.selectbox("💱 Mata Uang", options=["IDR", "EUR", "USD", "GBP"], index=0)

# ── Filter Panel (Main Content Configurator) ─────────────────────────────────
st.markdown('<div class="filter-panel">', unsafe_allow_html=True)
st.markdown('<h3>🛠️ Filter & Konfigurasi Laptop</h3>', unsafe_allow_html=True)

# Row 1: Brand, Product, Category
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown('<div class="cfg-label">🏢 Manufacturer</div>', unsafe_allow_html=True)
    company_list = sorted(category_options.get('Company', []))
    company = st.selectbox("Manufacturer", company_list, index=0, label_visibility="collapsed", key="company_select")

    # Detect company change and reset product
    if st.session_state.prev_company != company:
        st.session_state.selected_product = None
        st.session_state.prev_company = company
        st.rerun()

with c2:
    st.markdown('<div class="cfg-label">📦 Product Line</div>', unsafe_allow_html=True)
    product_list = sorted(df_raw[df_raw['Company'] == company]['Product'].dropna().unique().tolist()) if not df_raw.empty else []
    if not product_list:
        product = st.selectbox("Product", ["No products available"], label_visibility="collapsed", key="product_select")
    else:
        default_idx = 0
        if st.session_state.selected_product and st.session_state.selected_product in product_list:
            default_idx = product_list.index(st.session_state.selected_product)
        product = st.selectbox("Product", product_list, index=default_idx, label_visibility="collapsed", key="product_select")
        st.session_state.selected_product = product

with c3:
    st.markdown('<div class="cfg-label">📂 Category</div>', unsafe_allow_html=True)
    type_name = st.selectbox("Category", sorted(category_options.get('TypeName', [])), label_visibility="collapsed")

# Row 2: Processor, Graphics, RAM, OS
c4, c5, c6, c7 = st.columns(4)
with c4:
    st.markdown('<div class="cfg-label">⚙️ Processor Brand</div>', unsafe_allow_html=True)
    cpu_brand = st.selectbox("Processor", sorted(category_options.get('Cpu_Brand', [])), label_visibility="collapsed")
with c5:
    st.markdown('<div class="cfg-label">🎮 Graphics Brand</div>', unsafe_allow_html=True)
    gpu_brand = st.selectbox("Graphics", sorted(category_options.get('Gpu_Brand', [])), label_visibility="collapsed")
with c6:
    st.markdown('<div class="cfg-label">💾 RAM (GB)</div>', unsafe_allow_html=True)
    ram = st.selectbox("RAM", [2, 4, 6, 8, 12, 16, 24, 32, 64], index=3, label_visibility="collapsed")
with c7:
    st.markdown('<div class="cfg-label">🖥️ Operating System</div>', unsafe_allow_html=True)
    opsys = st.selectbox("OS", sorted(category_options.get('OpSys', [])), label_visibility="collapsed")

# Row 3: Display & Portability
c8, c9, c10 = st.columns(3)
with c8:
    st.markdown('<div class="cfg-label">📐 Screen Size (inches)</div>', unsafe_allow_html=True)
    inches = st.slider("Screen", min_value=10.1, max_value=18.4, value=15.6, step=0.1, label_visibility="collapsed")
with c9:
    st.markdown('<div class="cfg-label">⚖️ Weight (kg)</div>', unsafe_allow_html=True)
    weight = st.number_input("Weight", min_value=0.5, max_value=5.0, value=1.8, step=0.01, label_visibility="collapsed")
with c10:
    st.markdown('<div class="cfg-label">🖼️ Total Pixels</div>', unsafe_allow_html=True)
    total_pixels = st.number_input("Pixels", min_value=500000, max_value=10000000, value=2073600, step=10000, label_visibility="collapsed", help="e.g. 1920×1080 = 2,073,600")

# Row 4: Storage + Touchscreen + Button
c11, c12, c13 = st.columns([3, 2, 1])
with c11:
    st.markdown('<div class="cfg-label">💿 Storage</div>', unsafe_allow_html=True)
    scol1, scol2, scol3, scol4 = st.columns(4)
    with scol1:
        has_ssd = st.checkbox("SSD", value=True)
    with scol2:
        has_hdd = st.checkbox("HDD", value=False)
    with scol3:
        has_hybrid = st.checkbox("Hybrid", value=False)
    with scol4:
        has_flash = st.checkbox("Flash", value=False)
with c12:
    st.markdown('<div class="cfg-label">👆 Touchscreen</div>', unsafe_allow_html=True)
    touchscreen = st.checkbox("Enable", value=False)
with c13:
    st.write("")
    st.write("")
    predict_btn = st.button("🔮 Prediksi Harga", type="primary", use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)

# ── Prediction & Results ─────────────────────────────────────────────────────
if predict_btn:
    if not product or product == "No products available":
        st.error("Silakan pilih Product Line yang valid untuk Manufacturer yang dipilih.")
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

    with st.spinner("Menganalisis data pasar & menghitung prediksi..."):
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
            <div class="price-sub">Perkiraan Harga Pasar &nbsp;|&nbsp; {SYMBOLS['EUR']}{pred_eur:,.2f} EUR</div>
        </div>
    """, unsafe_allow_html=True)

    # ── Selling Points ─────────────────────────────────────────────────────
    st.markdown("<div class='section-title'>🏷️ Keunggulan Produk Ini</div>", unsafe_allow_html=True)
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
    st.markdown("<div class='section-title'>🎯 Insight Bisnis</div>", unsafe_allow_html=True)
    rec_text = business_recommendation(pred_eur, input_dict, df_raw)
    st.markdown(f"""
        <div class="insight-box">
            <h4>📊 Analisis Pasar</h4>
            <p>{rec_text}</p>
        </div>
    """, unsafe_allow_html=True)

    # ── Specs Summary ──────────────────────────────────────────────────────
    st.markdown("<div class='section-title'>📋 Spesifikasi Pilihan Anda</div>", unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.metric("Brand", company)
        st.metric("Kategori", type_name)
    with s2:
        st.metric("RAM", f"{ram} GB")
        storage_list = [s for s, flag in [("SSD", has_ssd), ("HDD", has_hdd), ("Hybrid", has_hybrid), ("Flash", has_flash)] if flag]
        st.metric("Storage", ", ".join(storage_list) if storage_list else "None")
    with s3:
        st.metric("Layar", f'{inches}"')
        st.metric("Berat", f"{weight} kg")
    with s4:
        st.metric("Prosesor", cpu_brand)
        st.metric("Grafis", gpu_brand)

    # ── Similar Products ───────────────────────────────────────────────────
    st.markdown("<div class='section-title'>🔍 Pelanggan Juga Melihat</div>", unsafe_allow_html=True)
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
                            {row['Cpu'][:30]}{'...' if len(row['Cpu'])>30 else ''} &bull; {row['Gpu'][:30]}{'...' if len(row['Gpu'])>30 else ''}
                        </div>
                        <div class="price">{SYMBOLS['EUR']}{row['Price_euros']:,.2f}</div>
                    </div>
                """, unsafe_allow_html=True)
    else:
        st.info("Tidak ada produk serupa dalam rentang dataset. Coba ubah spesifikasi Anda.")

    # ── Model Metrics (collapsible) ────────────────────────────────────────
    with st.expander("📈 Performa Model & Detail"):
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
        st.info(f"**Model:** {bundle.get('model_name', 'Unknown')} | **Fitur:** {len(bundle.get('feature_names', []))} | **Encoding:** pd.get_dummies (drop_first={bundle['encoding']['drop_first']})")

else:
    # ── Empty State ────────────────────────────────────────────────────────
    st.info("👆 **Atur konfigurasi laptop** di panel Filter di atas, lalu klik **Prediksi Harga**.")
    st.markdown("""
        <div style="text-align:center; margin-top:3rem; color:#888;">
            <p style="font-size:1.2rem;">✨ Selamat Datang di <strong>Big Bang Laptop Sales</strong> ✨</p>
            <p>Pilih spesifikasi laptop ideal Anda dan model Extra Trees kami akan memperkirakan harga pasar yang adil,<br>
            menyoroti keunggulan produk, dan merekomendasikan produk serupa dari katalog kami.</p>
        </div>
    """, unsafe_allow_html=True)

# ── About This Project ───────────────────────────────────────────────────────
with st.expander("ℹ️ Tentang Proyek Ini"):
    st.markdown("""
    **Digital Skola DS59 - Big Bang Final Project**

    Aplikasi prediksi harga laptop ini dibangun sebagai bagian dari bootcamp Data Science Digital Skola.

    **Dataset:** [Laptop Price - Kaggle](https://www.kaggle.com/datasets/muhammetvarl/laptop-price)
    - 1,303 data laptop dengan 13 fitur
    - Target: Price in Euros (€174 - €6,099)

    **Pendekatan:**
    - Feature engineering (brand CPU/GPU, tipe storage, resolusi layar)
    - Outlier removal dengan metode 3×IQR
    - One-hot encoding untuk fitur kategorikal
    - Extra Trees Regressor dengan evaluasi hyperparameter tuning

    **Tim:**
    1. Fitria Novananda - Koordinasi + Slide
    2. Rivaldo Haryono - EDA & Visualisasi
    3. Rafael Wiliam Tan & Efraim Imanuel Parasak - Preprocessing & Model Training
    4. Nastiti Yuanti - Evaluasi Model & Dokumentasi
    5. Morteza Ali - Streamlit Deployment
    """)

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Digital Skola DS59 — Big Bang Final Project | Dibangun dengan Streamlit & Scikit-Learn")
