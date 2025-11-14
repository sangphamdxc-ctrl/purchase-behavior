import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# SHAP cho giải thích mô hình
import shap

# Bỏ qua cảnh báo
import warnings
warnings.filterwarnings('ignore')

# ================================
# Load model và preprocessor
# ================================
MODEL_PATH = "models/best_purchase_decision_model.pkl"
PREPROCESSOR_PATH = "models/preprocessor.pkl"

@st.cache_resource
def load_model_and_preprocessor():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(PREPROCESSOR_PATH, "rb") as f:
        preprocessor = pickle.load(f)
    return model, preprocessor

model, preprocessor = load_model_and_preprocessor()

X_ref = pd.read_csv("data/X.csv")

# ================================
# Giao diện nhập liệu
# ================================
st.title("Ứng dụng Dự đoán Khách hàng Mua hàng")
st.write("Nhập thông tin khách hàng để dự đoán khả năng mua.")

with st.form("input_form"):
    input_data = {}
    for col in X_ref.columns:
        if np.issubdtype(X_ref[col].dtype, np.number):
            default_val = float(X_ref[col].median()) if not X_ref[col].isnull().all() else 0.0
            input_data[col] = st.number_input(f"{col}", value=default_val)
        else:
            # Nếu là categorical thì cho chọn từ unique values
            unique_vals = X_ref[col].dropna().unique().tolist()
            if len(unique_vals) == 0:
                unique_vals = ["N/A"]
            input_data[col] = st.selectbox(f"{col}", options=unique_vals)
    submitted = st.form_submit_button("Dự đoán")

if submitted:
    df_input = pd.DataFrame([input_data])
    try:
        X_processed = preprocessor.transform(df_input)
        y_pred_proba = model.predict_proba(X_processed)[0,1]
        y_pred = (y_pred_proba >= 0.5).astype(int)

        st.success(f"Xác suất mua: {y_pred_proba:.2%}")
        if y_pred:
            st.write("Khách hàng này **có khả năng cao sẽ mua**.")
        else:
            st.write("Khách hàng này **không có khả năng mua**.")

        # Biểu đồ gauge-like (simple)
        fig, ax = plt.subplots(figsize=(5,2))
        ax.barh([0], [y_pred_proba], color="green" if y_pred else "red")
        ax.set_xlim(0,1)
        ax.set_yticks([])
        ax.set_xlabel("Xác suất mua")
        st.pyplot(fig)

        # SHAP explanation cho cá nhân
        #####
        if model.__class__.__name__ == "XGBClassifier":
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_processed)
        else:
            explainer = shap.Explainer(model, X_processed)
            shap_values = explainer(X_processed)
        #####
        
    except Exception as e:
        st.error(f"Lỗi khi chạy dự đoán: {e}")

# ================================
# Upload file CSV để dự đoán hàng loạt
# ================================
st.header("Dự đoán hàng loạt từ file CSV")
file = st.file_uploader("Tải lên file CSV", type=["csv"])
if file is not None:
    df_uploaded = pd.read_csv(file)
    try:
        X_processed = preprocessor.transform(df_uploaded)
        y_pred_proba = model.predict_proba(X_processed)[:,1]
        y_pred = (y_pred_proba >= 0.5).astype(int)
        df_uploaded["probability"] = y_pred_proba
        df_uploaded["prediction"] = y_pred

        st.dataframe(df_uploaded.head())
        csv_out = df_uploaded.to_csv(index=False).encode("utf-8")
        st.download_button("Tải kết quả CSV", data=csv_out, file_name="predictions.csv")

        # Histogram phân bố xác suất
        st.subheader("Phân bố xác suất dự đoán")
        fig, ax = plt.subplots()
        ax.hist(y_pred_proba, bins=20, color="skyblue", edgecolor="black")
        ax.set_xlabel("Xác suất mua")
        ax.set_ylabel("Số lượng khách hàng")
        st.pyplot(fig)

        # ROC Curve nếu có nhãn thật
        if "purchase_decision" in df_uploaded.columns:
            fpr, tpr, _ = roc_curve(df_uploaded["purchase_decision"], y_pred_proba)
            roc_auc = auc(fpr, tpr)
            st.subheader("Đường cong ROC")
            fig, ax = plt.subplots()
            ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
            ax.plot([0,1],[0,1], linestyle="--", color="gray")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend()
            st.pyplot(fig)

        # Feature importance nếu model hỗ trợ
        if hasattr(model, "feature_importances_"):
            st.subheader("Độ quan trọng của đặc trưng")
            try:
                feature_names = preprocessor.get_feature_names_out()
            except:
                feature_names = X_ref.columns #all_features
            importances = model.feature_importances_
            indices = np.argsort(importances)[-15:]
            fig, ax = plt.subplots()
            ax.barh(range(len(indices)), importances[indices], align="center")
            ax.set_yticks(range(len(indices)))
            ax.set_yticklabels([feature_names[i] for i in indices])
            ax.set_xlabel("Importance")
            st.pyplot(fig)

        # SHAP summary plot cho toàn bộ dataset
        st.subheader("SHAP Summary Plot (tập dữ liệu)")
        ###
        if model.__class__.__name__ == "XGBClassifier":
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_processed)
        else:
            explainer = shap.Explainer(model, X_processed)
            shap_values = explainer(X_processed)
        ###
        ###
        fig_summary = shap.summary_plot(shap_values, X_processed, cmap="viridis",
                    feature_names=preprocessor.get_feature_names_out(), show=False)
        st.pyplot(fig_summary)
        ###
        ###
        

    except Exception as e:
        st.error(f"Lỗi khi dự đoán file CSV: {e}")
