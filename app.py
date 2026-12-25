from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="Prediksi Risiko SPPG MBG", layout="wide")
st.title("Prediksi Risiko SPPG – Program MBG")
st.caption("Klasifikasi biner: Berisiko (Marginal atau Non-Compliant) dan Tidak Berisiko.")
FEATURES = ["kitchen_daily_capacity_portions", "raw_ingredient_cost_per_portion_idr",
            "delivery_distance_km", "transit_time_minutes", "food_arrival_temperature_celsius",
            "local_farmer_sourcing_pct", "transit_cooling_rate_c_per_min"]
LABELS = ["Kapasitas dapur (porsi/hari)", "Biaya bahan per porsi (Rp)",
          "Jarak pengiriman (km)", "Waktu tempuh (menit)", "Suhu saat tiba (°C)",
          "Sumber petani lokal (%)", "Laju pendinginan (°C/menit)"]
TIER = "bgn_program_compliance_tier"
RISK = ["Marginal-Quality-At-Risk", "Non-Compliant-Intervention-Required"]

@st.cache_resource
def train():
    df = pd.read_csv(Path(__file__).parent / "indonesia_mbg_nationwide_enriched_2026.csv")
    X = df[FEATURES]
    y = df[TIER].isin(RISK).astype(int)
    xt, xv, yt, yv = train_test_split(X, y, test_size=.2, stratify=df[TIER], random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
    grid = GridSearchCV(pipe, {"knn__n_neighbors": [1,3,5,7,9,11,15,21,25],
                              "knn__weights": ["uniform","distance"]}, cv=cv, scoring="f1")
    grid.fit(xt, yt)
    models = {"KNN (tuning)": grid.best_estimator_, "Naive Bayes": GaussianNB().fit(xt, yt)}
    return df, models, xv, yv, grid.best_params_

with st.spinner("Menyiapkan model, proses pertama dapat memerlukan waktu..."):
    df, models, xv, yv, params = train()

tab1, tab2 = st.tabs(["Prediksi", "Evaluasi model"])
with tab1:
    model_name = st.selectbox("Model", list(models))
    st.subheader("Masukkan kondisi distribusi")
    values = {}
    for col, label in zip(FEATURES, LABELS):
        low, high = float(df[col].min()), float(df[col].max())
        values[col] = st.number_input(label, min_value=low, max_value=high,
                                      value=float(df[col].median()), format="%.3f")
    if st.button("Prediksi risiko", type="primary"):
        row = pd.DataFrame([values], columns=FEATURES)
        pred = int(models[model_name].predict(row)[0])
        proba = float(models[model_name].predict_proba(row)[0, 1])
        st.write("### Hasil: " + ("Berisiko" if pred else "Tidak Berisiko"))
        st.metric("Estimasi probabilitas kelas Berisiko", f"{proba:.1%}")
        st.caption("Skor model bukan jaminan kondisi nyata; gunakan sebagai pendukung evaluasi.")
with tab2:
    st.subheader("Evaluasi data uji (20%)")
    st.write("Parameter KNN terbaik:", params)
    for name, model in models.items():
        pred = model.predict(xv)
        st.markdown("#### " + name)
        a,b,c,d = st.columns(4)
        a.metric("Akurasi", f"{accuracy_score(yv,pred):.3f}")
        b.metric("Presisi", f"{precision_score(yv,pred,zero_division=0):.3f}")
        c.metric("Recall", f"{recall_score(yv,pred,zero_division=0):.3f}")
        d.metric("F1", f"{f1_score(yv,pred,zero_division=0):.3f}")
        st.dataframe(pd.DataFrame(confusion_matrix(yv,pred,labels=[0,1]),
            index=["Aktual Tidak Berisiko","Aktual Berisiko"],
            columns=["Prediksi Tidak Berisiko","Prediksi Berisiko"]))
