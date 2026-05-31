import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "laptop_price.csv")

st.set_page_config(page_title="Laptop Price Predictor", page_icon="💻", layout="wide")

@st.cache_resource
def load_model_bundle():
    path = os.path.join(BASE_DIR, "laptop_price_model.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)

@st.cache_data
def load_product_mapping():
    """Load Company -> Products mapping from the dataset."""
    if not os.path.exists(CSV_PATH):
        return {}
    df = pd.read_csv(CSV_PATH, encoding='latin1')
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

st.title("💻 Laptop Price Predictor")
st.markdown("Predict laptop prices based on specifications using a **Machine Learning** model.")

bundle = load_model_bundle()
product_mapping = load_product_mapping()

if bundle is None:
    st.error("Model file `laptop_price_model.pkl` not found. Please run the notebook first to generate the model.")
    st.stop()

category_options = bundle['category_options']

st.sidebar.header("🔧 Laptop Specifications")

company = st.sidebar.selectbox("Company", sorted(category_options.get('Company', [])))

# Dynamic Product dropdown based on selected Company
if product_mapping and company in product_mapping:
    product_options = product_mapping[company]
    # Default to first product, or a sensible default if available
    default_product = product_options[0] if product_options else ""
else:
    product_options = []
    default_product = ""

product = st.sidebar.selectbox("Product", product_options, index=0 if product_options else None)

type_name = st.sidebar.selectbox("TypeName", sorted(category_options.get('TypeName', [])))
opsys = st.sidebar.selectbox("Operating System", sorted(category_options.get('OpSys', [])))
cpu_brand = st.sidebar.selectbox("CPU Brand", sorted(category_options.get('Cpu_Brand', [])))
gpu_brand = st.sidebar.selectbox("GPU Brand", sorted(category_options.get('Gpu_Brand', [])))

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Numerical Features")

inches = st.sidebar.slider("Screen Size (inches)", min_value=10.1, max_value=18.4, value=15.6, step=0.1)
ram = st.sidebar.selectbox("RAM (GB)", [2, 4, 6, 8, 12, 16, 24, 32, 64], index=3)
weight = st.sidebar.number_input("Weight (kg)", min_value=0.5, max_value=5.0, value=1.8, step=0.01)
total_pixels = st.sidebar.number_input("Total Pixels (Width × Height)", min_value=500000, max_value=10000000, value=2073600, step=10000)

st.sidebar.markdown("---")
st.sidebar.subheader("✅ Storage & Features")

has_ssd = st.sidebar.checkbox("Has SSD", value=True)
has_hdd = st.sidebar.checkbox("Has HDD", value=False)
has_hybrid = st.sidebar.checkbox("Has Hybrid Storage", value=False)
has_flash = st.sidebar.checkbox("Has Flash Storage", value=False)
touchscreen = st.sidebar.checkbox("Touchscreen", value=False)

input_dict = {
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

if st.sidebar.button("🔮 Predict Price", type="primary", use_container_width=True):
    with st.spinner("Predicting..."):
        prepared = prepare_input_for_prediction(input_dict, bundle)
        prediction = bundle['model'].predict(prepared)[0]

    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("### 💰 Predicted Price")
        st.markdown(f"# **€{prediction:,.2f}**")

    st.markdown("---")
    st.subheader("📋 Input Summary")

    summary_data = {
        "Feature": [
            "Company", "Product", "Type", "Screen Size", "RAM",
            "OS", "Weight", "CPU Brand", "GPU Brand",
            "SSD", "HDD", "Hybrid", "Flash", "Total Pixels", "Touchscreen"
        ],
        "Value": [
            company, product, type_name, f"{inches}\"", f"{ram} GB",
            opsys, f"{weight} kg", cpu_brand, gpu_brand,
            "Yes" if has_ssd else "No",
            "Yes" if has_hdd else "No",
            "Yes" if has_hybrid else "No",
            "Yes" if has_flash else "No",
            f"{total_pixels:,}",
            "Yes" if touchscreen else "No"
        ]
    }
    st.table(pd.DataFrame(summary_data))

with st.expander("📈 Model Performance Metrics"):
    metrics = bundle.get('metrics', {})
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("MAE (Mean Absolute Error)", f"€{metrics.get('MAE', 'N/A')}")
    with col2:
        st.metric("RMSE (Root Mean Squared Error)", f"€{metrics.get('RMSE', 'N/A')}")
    with col3:
        r2 = metrics.get('R2', 0)
        st.metric("R² Score", f"{r2:.4f}" if isinstance(r2, (int, float)) else "N/A")

    st.markdown("---")
    col4, col5 = st.columns(2)
    with col4:
        st.metric("CV RMSE (Mean)", f"€{metrics.get('CV_RMSE_mean', 'N/A')}")
    with col5:
        cv_r2 = metrics.get('CV_R2_mean', 0)
        st.metric("CV R² (Mean)", f"{cv_r2:.4f}" if isinstance(cv_r2, (int, float)) else "N/A")

    st.info(f"**Model:** {bundle.get('model_name', 'Unknown')} | **Features:** {len(bundle.get('feature_names', []))} | **Encoding:** pd.get_dummies (drop_first=False)")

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
    - Gradient Boosting Regressor with hyperparameter tuning

    **Team:**
    1. Fitria Novananda - Coordination + Slides
    2. Rivaldo Haryono - EDA & Visualization
    3. Rafael Wiliam Tan & Efraim Imanuel Parasak - Preprocessing & Model Training
    4. Nastiti Yuanti - Model Evaluation & Documentation
    5. Morteza Ali - Streamlit Deployment
    """)
