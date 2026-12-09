import streamlit as st, torch, torch.nn as nn, pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

class ChurnNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())
    def forward(self, x):
        return self.net(x)

@st.cache_resource
def load_all():
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    df = pd.read_csv(url)
    df = df.drop(columns=['customerID'])
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna()
    X = df.drop(columns=['Churn'])
    num_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    preprocessor = ColumnTransformer([
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), num_cols),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat_cols)
    ])
    preprocessor.fit(X)
    model = ChurnNet(45)
    model.load_state_dict(torch.load('churn_model.pth', map_location='cpu'))
    model.eval()
    return model, preprocessor

model, preprocessor = load_all()

st.title("Prediksi Customer Churn - Telco")
st.write("Model: PyTorch [64, 32] | Val Accuracy: 0.79 | Muhammad Anggaraksa Pratama - 202343501589")
st.header("Masukkan Data Pelanggan")

gender = st.selectbox("Gender", ["Male", "Female"])
SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
Partner = st.selectbox("Partner", ["Yes", "No"])
Dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.slider("Tenure (bulan)", 0, 72, 12)
PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
MonthlyCharges = st.number_input("Monthly Charges", 0.0, 200.0, 65.0)
TotalCharges = st.number_input("Total Charges", 0.0, 10000.0, 1000.0)
Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

if st.button("Prediksi"):
    input_dict = {'gender': gender, 'SeniorCitizen': SeniorCitizen, 'Partner': Partner, 'Dependents': Dependents, 'tenure': tenure, 'PhoneService': PhoneService, 'MultipleLines': 'No', 'InternetService': InternetService, 'OnlineSecurity': 'No', 'OnlineBackup': 'No', 'DeviceProtection': 'No', 'TechSupport': 'No', 'StreamingTV': 'No', 'StreamingMovies': 'No', 'Contract': Contract, 'PaperlessBilling': 'Yes', 'PaymentMethod': 'Electronic check', 'MonthlyCharges': MonthlyCharges, 'TotalCharges': TotalCharges}
    df_input = pd.DataFrame([input_dict])
    X_p = preprocessor.transform(df_input)
    if hasattr(X_p, 'toarray'):
        X_p = X_p.toarray()
    with torch.no_grad():
        prob = model(torch.FloatTensor(X_p)).item()
    st.metric("Probabilitas Churn", f"{prob:.2%}")
    if prob > 0.5:
        st.error("HASIL: Pelanggan DIPREDIKSI CHURN (Berhenti)")
        st.write("Rekomendasi: Berikan promo retensi / diskon langganan.")
    else:
        st.success("HASIL: Pelanggan DIPREDIKSI TIDAK CHURN (Loyal)")
        st.write("Rekomendasi: Pertahankan dengan layanan berkualitas.")