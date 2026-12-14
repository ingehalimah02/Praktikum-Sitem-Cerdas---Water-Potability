import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Mengatur konfigurasi halaman aplikasi
st.set_page_config(page_title="Prediksi Kelayakan Air Minum", layout="centered")

# Memuat pipeline model yang sudah disimpan
@st.cache_resource
def load_model_viz():
    return joblib.load('model.pkl')

pipeline_viz = load_model_viz()
imputer_viz = pipeline_viz['imputer']
scaler_viz = pipeline_viz['scaler']
model_viz = pipeline_viz['model']

st.title("🚰 Prediksi Kelayakan Air Minum")
st.write("Aplikasi ini memprediksi apakah air layak dikonsumsi berdasarkan parameter fisikokimia.")

# Nilai median dari data latih asli sebagai default nilai input
median_values_viz = {
    'ph': 7.0368, 
    'Hardness': 196.9676,
    'Solids': 20927.8336,
    'Chloramines': 7.1303,
    'Sulfate': 333.0735,
    'Conductivity': 421.8850,
    'Organic_carbon': 14.2183,
    'Trihalomethanes': 66.6225,
    'Turbidity': 3.9550
}

# Sidebar / Form Input untuk 9 parameter fisikokimia air
st.sidebar.header("Parameter Input Kualitas Air")

ph = st.sidebar.number_input("pH Air", min_value=0.0, max_value=14.0, value=median_values_viz['ph'], step=0.1)
Hardness = st.sidebar.number_input("Hardness (Kekerasan)", min_value=0.0, value=median_values_viz['Hardness'], step=1.0)
Solids = st.sidebar.number_input("Solids (Zat Padat Terlarut)", min_value=0.0, value=median_values_viz['Solids'], step=10.0)
Chloramines = st.sidebar.number_input("Chloramines (Kloramina)", min_value=0.0, value=median_values_viz['Chloramines'], step=0.1)
Sulfate = st.sidebar.number_input("Sulfate (Sulfat)", min_value=0.0, value=median_values_viz['Sulfate'], step=1.0)
Conductivity = st.sidebar.number_input("Conductivity (Daya Hantar Listrik)", min_value=0.0, value=median_values_viz['Conductivity'], step=1.0)
Organic_carbon = st.sidebar.number_input("Organic_carbon (Karbon Organik)", min_value=0.0, value=median_values_viz['Organic_carbon'], step=0.1)
Trihalomethanes = st.sidebar.number_input("Trihalomethanes (Trihalometana)", min_value=0.0, value=median_values_viz['Trihalomethanes'], step=0.1)
Turbidity = st.sidebar.number_input("Turbidity (Kekeruhan)", min_value=0.0, value=median_values_viz['Turbidity'], step=0.1)

# Membuat DataFrame input dengan format 9 kolom awal
input_data_viz = pd.DataFrame([[ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity]], 
                              columns=['ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity'])

# Memulai tahapan pra-pemrosesan
# 1. Imputasi data kosong
input_imputed_array_viz = imputer_viz.transform(input_data_viz)
input_imputed_df_viz = pd.DataFrame(input_imputed_array_viz, columns=input_data_viz.columns)

# 2. Rekayasa fitur baru sesuai logika latih
input_imputed_df_viz['Hardness_Solids_Ratio'] = input_imputed_df_viz['Hardness'] / input_imputed_df_viz['Solids']
input_imputed_df_viz['Sulfate_Hardness_Ratio'] = input_imputed_df_viz['Sulfate'] / input_imputed_df_viz['Hardness']
input_imputed_df_viz['pH_Hardness_Product'] = input_imputed_df_viz['ph'] * input_imputed_df_viz['Hardness']
input_imputed_df_viz['Solids_Sulfate_Diff'] = input_imputed_df_viz['Solids'] - input_imputed_df_viz['Sulfate']

# 3. Standardisasi fitur dengan StandardScaler (menjaga format DataFrame)
input_scaled_array_viz = scaler_viz.transform(input_imputed_df_viz)
input_scaled_df_viz = pd.DataFrame(input_scaled_array_viz, columns=input_imputed_df_viz.columns)

# Melakukan prediksi
prediction_viz = model_viz.predict(input_scaled_df_viz)[0]
probabilities_viz = model_viz.predict_proba(input_scaled_df_viz)[0]

# Tampilkan Hasil Prediksi
st.subheader("Hasil Prediksi Kelayakan Air")

if prediction_viz == 1:
    st.success(f"✅ **Layak Minum** (Probabilitas: {probabilities_viz[1]*100:.2f}%)")
else:
    st.error(f"❌ **Tidak Layak Minum** (Probabilitas: {probabilities_viz[0]*100:.2f}%)")

# Menampilkan visualisasi probabilitas
st.write("**Rincian Probabilitas Prediksi:**")
prob_df_viz = pd.DataFrame({
    'Status': ['Tidak Layak Minum (0)', 'Layak Minum (1)'],
    'Probabilitas (%)': [probabilities_viz[0]*100, probabilities_viz[1]*100]
})
st.bar_chart(data=prob_df_viz, x='Status', y='Probabilitas (%)')

# Catatan Keterbatasan Aplikasi
st.warning("⚠️ **Catatan Penting:** Prediksi ini murni berdasarkan model kecerdasan buatan berbasis statistik dan bukan merupakan pengganti hasil validasi laboratorium biologi dan kimia fisik yang resmi.")
