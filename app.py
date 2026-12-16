import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# KONFIGURASI HALAMAN STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Laptop Secondhand Price Intelligence",
    page_icon="💻",
    layout="wide"
)

MODEL_PATH = "model_laptop.joblib"
THRESHOLD = 0.30  # Ambang batas kewajaran harga (±30%)

# FUNGSI FEATURE ENGINEERING (NOTEBOOK DAY 2 & DAY 3)
# ==============================================================================
CPU_SCORE_MAP = {
    "Entry (Celeron/Pentium/Athlon)": 1.0,
    "Mid-Low (Core i3 / Ryzen 3)": 2.0,
    "Mid-High (Core i5 / Ryzen 5)": 3.0,
    "High (Core i7 / Ryzen 7 / M1-M2)": 4.0,
    "Ultra (Core i9 / Ryzen 9 / M3-M4)": 5.0,
    "Other/Unknown": 1.5,
}

GPU_SCORE_MAP = {
    "Integrated GPU": 1.0,
    "Entry Dedicated (MX / GTX 1050-1650)": 2.5,
    "Mid Dedicated (RTX 2050-3060 / RX 6000)": 3.8,
    "High Dedicated (RTX 3070-4090 / RX 7000)": 5.0,
    "Apple Silicon GPU": 3.5,
    "Other/Unknown": 1.5,
}

COND_FACTOR_MAP = {
    "New (Bekas Baru)": 1.15,
    "Like New": 1.05,
    "Good": 0.95,
    "Fair": 0.80,
    "For Parts": 0.50,
}


def extract_cpu_tier(proc: str) -> str:
    p = str(proc).lower()
    if any(k in p for k in ["i9", "ryzen 9", "m3", "m4", "ultra 9"]):
        return "Ultra (Core i9 / Ryzen 9 / M3-M4)"
    if any(k in p for k in ["i7", "ryzen 7", "m1", "m2", "ultra 7"]):
        return "High (Core i7 / Ryzen 7 / M1-M2)"
    if any(k in p for k in ["i5", "ryzen 5", "ultra 5"]):
        return "Mid-High (Core i5 / Ryzen 5)"
    if any(k in p for k in ["i3", "ryzen 3"]):
        return "Mid-Low (Core i3 / Ryzen 3)"
    if any(k in p for k in ["celeron", "pentium", "athlon", "n4020", "n4120", "n100"]):
        return "Entry (Celeron/Pentium/Athlon)"
    return "Other/Unknown"


def extract_gpu_tier(gpu: str, gpu_type: str = "") -> str:
    g = f"{gpu} {gpu_type}".lower()
    if any(k in g for k in ["rtx 3070", "rtx 3080", "rtx 3090", "rtx 4060", "rtx 4070", "rtx 4080", "rtx 4090", "rx 7"]):
        return "High Dedicated (RTX 3070-4090 / RX 7000)"
    if any(k in g for k in ["rtx 20", "rtx 3050", "rtx 3060", "gtx 1660", "rx 6", "quadro"]):
        return "Mid Dedicated (RTX 2050-3060 / RX 6000)"
    if any(k in g for k in ["gtx", "mx1", "mx2", "mx3", "mx4", "mx5", "radeon r", "dedicated"]):
        return "Entry Dedicated (MX / GTX 1050-1650)"
    if any(k in g for k in ["apple", "m1", "m2", "m3", "m4"]):
        return "Apple Silicon GPU"
    if any(k in g for k in ["intel", "uhd", "iris", "hd graphics", "vega", "integrated", "on-board"]):
        return "Integrated GPU"
    return "Other/Unknown"


def extract_cpu_gen(proc: str) -> int:
    p = str(proc).lower()
    m_intel = re.search(r"i[3579][-\s]?(\d{4,5})", p)
    if m_intel:
        digits = m_intel.group(1)
        return int(digits[:2]) if len(digits) == 5 else int(digits[0])
    m_amd = re.search(r"ryzen\s*[3579]\s*(\d)\d{3}", p)
    if m_amd:
        return int(m_amd.group(1))
    m_apple = re.search(r"\bm([1-4])\b", p)
    if m_apple:
        return 10 + int(m_apple.group(1))
    return 8


def is_gaming_pro_keyword(title: str, proc: str, gpu: str) -> int:
    text = f"{title} {proc} {gpu}".lower()
    keywords = [
        "rog", "tuf", "legion", "nitro", "predator", "omen", "victus",
        "alienware", "pavilion gaming", "ideapad gaming", "msi gf", "katana",
        "rtx", "gtx", "macbook pro", "thinkpad x1", "workstation", "quadro"
    ]
    return 1 if any(k in text for k in keywords) else 0


def build_feature_row(
    brand: str,
    model_title: str,
    processor: str,
    ram_gb: float,
    storage_gb: float,
    storage_type: str,
    gpu: str,
    gpu_type: str,
    screen_size: float,
    condition: str,
) -> pd.DataFrame:
    cond_clean = "New (Bekas Baru)" if condition.strip().lower() == "new" else condition.strip()
    c_tier = extract_cpu_tier(processor)
    g_tier = extract_gpu_tier(gpu, gpu_type)
    c_gen = extract_cpu_gen(processor)

    c_score = CPU_SCORE_MAP.get(c_tier, 1.5)
    g_score = GPU_SCORE_MAP.get(g_tier, 1.5)
    c_factor = COND_FACTOR_MAP.get(cond_clean, 0.95)

    spec_score = round(
        np.log2(max(ram_gb, 2)) * 2.0
        + np.log2(max(storage_gb, 32)) * 1.5
        + c_score * 2.5
        + g_score * 2.5,
        2,
    )
    val_cond_idx = round(spec_score * c_factor, 2)
    gaming_pro = is_gaming_pro_keyword(model_title, processor, gpu)
    spec_x_gen = round(spec_score * (1 + c_gen * 0.03), 2)

    return pd.DataFrame([{
        "ram_gb": float(ram_gb),
        "storage_gb": float(storage_gb),
        "screen_size": float(screen_size),
        "specification_score": spec_score,
        "value_condition_index": val_cond_idx,
        "cpu_gen": int(c_gen),
        "is_gaming_pro": int(gaming_pro),
        "spec_x_gen": spec_x_gen,
        "brand": brand.strip(),
        "cpu_tier": c_tier,
        "gpu_tier": g_tier,
        "gpu_type": gpu_type.strip(),
        "storage_type": storage_type.strip(),
        "condition": cond_clean,
    }])


# LOAD MODEL DARI FILE .JOBLIB (TANPA AUTO-TRAIN)
# ==============================================================================
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"File `{MODEL_PATH}` tidak ditemukan di folder aplikasi.")
        st.stop()

    bundle = joblib.load(MODEL_PATH)
    if isinstance(bundle, dict):
        return bundle.get("pipeline") or bundle.get("model") or next(iter(bundle.values()))
    return bundle


# LOGIKA PENGKATEGORIAN HARGA DI STREAMLIT
# ==============================================================================
def classify_price_status(offered_price: float, predicted_price: float, threshold: float = THRESHOLD):
    deviation = (offered_price - predicted_price) / predicted_price
    dev_pct = round(deviation * 100, 2)

    if deviation < -threshold:
        return (
            "Mencurigakan / Anomali (Terlalu Murah)",
            dev_pct,
            "error",
            "Harga berada lebih dari 30% di bawah estimasi pasar. Waspadai potensi minus hardware, unit rekondisi bermasalah, atau penipuan."
        )
    elif deviation > threshold:
        return (
            "Terlalu Mahal (Overpriced)",
            dev_pct,
            "warning",
            "Harga penawaran lebih dari 30% di atas nilai wajar spesifikasinya. Disarankan melakukan negosiasi harga atau mencari pembanding."
        )
    else:
        return (
            "Wajar (Fair Price)",
            dev_pct,
            "success",
            "Harga penawaran berada dalam rentang wajar (±30%) sesuai spesifikasi dan kondisi unit."
        )


# ANTARMUKA PENGGUNA / UI STREAMLIT
# ==============================================================================
model_pipeline = load_model()

st.title("💻 Deteksi Kewajaran & Anomali Harga Laptop Bekas")
st.caption("Masukkan spesifikasi laptop dan harga yang ditawarkan penjual untuk mengecek estimasi harga pasar serta status kewajarannya.")

st.divider()

with st.form("form_prediksi"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("1. Identitas & Kondisi")
        brand = st.selectbox(
            "Merek (Brand)",
            ["Lenovo", "Asus", "HP", "Dell", "Acer", "Apple", "MSI", "Axioo", "Advan", "Microsoft", "Other"]
        )
        model_title = st.text_input("Nama / Seri Laptop", value="ThinkPad T14 Gen 2")
        condition = st.selectbox(
            "Kondisi Fisik Unit",
            ["Like New", "Good", "Fair", "New (Bekas Baru)", "For Parts"]
        )
        screen_size = st.number_input("Ukuran Layar (Inci)", min_value=10.0, max_value=18.5, value=14.0, step=0.1)

    with col2:
        st.subheader("2. Performa & Memori")
        processor = st.text_input("Prosesor", value="Intel Core i7-1165G7")
        ram_gb = st.selectbox("Kapasitas RAM (GB)", [4, 8, 12, 16, 24, 32, 64], index=3)
        storage_gb = st.selectbox("Kapasitas Penyimpanan (GB)", [128, 256, 512, 1024, 2048], index=2)
        storage_type = st.selectbox("Tipe Penyimpanan", ["SSD", "HDD", "SSD + HDD", "eMMC"])

    with col3:
        st.subheader("3. Grafis & Harga Penawaran")
        gpu = st.text_input("Kartu Grafis (GPU)", value="Intel Iris Xe Graphics")
        gpu_type = st.selectbox(
            "Tipe GPU",
            ["Integrated/On-Board Graphics", "Dedicated Graphics"]
        )
        offered_price = st.number_input(
            "Harga yang Ditawarkan Penjual (Rp)",
            min_value=500_000,
            max_value=150_000_000,
            value=4_500_000,
            step=100_000,
            format="%d"
        )

    submitted = st.form_submit_button("Analisis Kewajaran Harga", use_container_width=True, type="primary")

if submitted:
    input_df = build_feature_row(
        brand=brand,
        model_title=model_title,
        processor=processor,
        ram_gb=ram_gb,
        storage_gb=storage_gb,
        storage_type=storage_type,
        gpu=gpu,
        gpu_type=gpu_type,
        screen_size=screen_size,
        condition=condition,
    )

    predicted_price = float(model_pipeline.predict(input_df)[0])
    status_label, dev_pct, alert_type, explanation = classify_price_status(offered_price, predicted_price)

    st.divider()
    st.subheader("📊 Hasil Analisis Harga")

    m1, m2, m3 = st.columns(3)
    m1.metric("Harga Penawaran Penjual", f"Rp {offered_price:,.0f}")
    m2.metric("Estimasi Harga Wajar (AI)", f"Rp {predicted_price:,.0f}")
    m3.metric("Selisih dari Harga Wajar", f"{dev_pct:+.2f}%", delta_color="off")

    if alert_type == "success":
        st.success(f"**Status: {status_label}** — {explanation}")
    elif alert_type == "warning":
        st.warning(f"**Status: {status_label}** — {explanation}")
    else:
        st.error(f"**Status: {status_label}** — {explanation}")

    with st.expander("Lihat Detail Skor Spesifikasi (Feature Engineering)"):
        st.dataframe(input_df, use_container_width=True)
