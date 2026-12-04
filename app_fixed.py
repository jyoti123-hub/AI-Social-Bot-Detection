import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(
    page_title="AI Social Bot Detection",
    page_icon="🤖",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "random_forest_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

if not MODEL_PATH.exists() or not SCALER_PATH.exists():
    st.error("Model files are missing. Keep random_forest_model.pkl and scaler.pkl in the same folder as app.py.")
    st.stop()

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

features = [
    "followers_count",
    "friends_count",
    "listed_count",
    "favourites_count",
    "statuses_count",
    "verified",
    "default_profile",
    "default_profile_image"
]

st.title("🤖 AI Based Social Media Bot Detection")
st.subheader("Explainable AI Using Behavioral and Network Analysis")

st.success("Random Forest Model Loaded Successfully")

st.divider()

st.header("📊 Model Performance")

col1, col2, col3 = st.columns(3)
col1.metric("Random Forest", "89.46%")
col2.metric("Decision Tree", "84.29%")
col3.metric("Logistic Regression", "75.36%")

st.divider()

st.header("🔍 Single Account Prediction")

with st.form("prediction_form"):
    followers = st.number_input("Followers Count", min_value=0)
    friends = st.number_input("Friends Count", min_value=0)
    listed = st.number_input("Listed Count", min_value=0)
    favourites = st.number_input("Favourites Count", min_value=0)
    statuses = st.number_input("Statuses Count", min_value=0)
    verified = st.selectbox("Verified", [0, 1])
    default_profile = st.selectbox("Default Profile", [0, 1])
    default_profile_image = st.selectbox("Default Profile Image", [0, 1])

    submit = st.form_submit_button("Predict Account")

if submit:
    data = pd.DataFrame([[
        followers, friends, listed, favourites, statuses,
        verified, default_profile, default_profile_image
    ]], columns=features)

    scaled_data = scaler.transform(data)
    prediction = model.predict(scaled_data)[0]

    if prediction == 1:
        st.error("🤖 Account classified as BOT")
    else:
        st.success("👤 Account classified as GENUINE")

st.divider()

st.header("📁 Multiple Account Prediction (CSV Upload)")
st.write("Upload a CSV file containing all 8 required features.")

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        missing = [col for col in features if col not in df.columns]

        if missing:
            st.error(f"Missing required columns: {missing}")
        elif df.empty:
            st.warning("The uploaded CSV is empty.")
        else:
            input_data = df[features].copy()

            if input_data.isnull().any().any():
                st.error("CSV contains missing values. Please clean the data.")
            else:
                scaled_data = scaler.transform(input_data)
                predictions = model.predict(scaled_data)

                results = df.copy()
                results["Prediction"] = [
                    "BOT" if p == 1 else "GENUINE"
                    for p in predictions
                ]

                st.subheader("Prediction Results")
                st.dataframe(results, use_container_width=True)

                bot_count = (predictions == 1).sum()
                genuine_count = (predictions == 0).sum()

                c1, c2, c3 = st.columns(3)
                c1.metric("Total Accounts", len(results))
                c2.metric("BOT Accounts", int(bot_count))
                c3.metric("GENUINE Accounts", int(genuine_count))

                fig, ax = plt.subplots()
                ax.bar(
                    ["BOT", "GENUINE"],
                    [bot_count, genuine_count]
                )
                ax.set_title("BOT vs GENUINE Accounts")
                ax.set_ylabel("Number of Accounts")
                st.pyplot(fig)
                plt.close(fig)

                csv = results.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Prediction Results",
                    data=csv,
                    file_name="bot_detection_results.csv",
                    mime="text/csv"
                )

    except Exception as e:
        st.error(f"Error processing CSV: {e}")

st.divider()
st.caption("AI Social Media Bot Detection | Random Forest | Explainable AI")
