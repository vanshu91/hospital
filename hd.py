import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

st.title("Hospital Disease Prediction App")

# Load data
df = pd.read_csv("hospital_data_100.csv")

st.subheader("Dataset Preview")
st.dataframe(df)

# Groupby result
st.subheader("Average Values by Disease")
st.write(df.groupby("Disease").mean())

# Features and target
X = df[["Fever", "BP", "Sugar"]]
Y = df["Disease"]

# Encode target
le = LabelEncoder()
y_enc = le.fit_transform(Y)

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42
)

# Model
model = DecisionTreeClassifier()
model.fit(X_train, Y_train)

# Accuracy
pred = model.predict(X_test)
accuracy = accuracy_score(Y_test, pred)

st.subheader("Model Accuracy")
st.success(f"Accuracy: {accuracy * 100:.2f}%")

# Prediction section
st.subheader("Predict Disease")

fever = st.number_input("Fever", min_value=0)
bp = st.number_input("Blood Pressure", min_value=0)
sugar = st.number_input("Sugar Level", min_value=0)

if st.button("Predict"):
    new_data = [[fever, bp, sugar]]
    prediction = model.predict(new_data)
    disease = le.inverse_transform(prediction)

    st.info(f"Predicted Disease: **{disease[0]}**")

    # ---------- Background Image ----------
st.markdown(
    """
    <style>
    .stApp {
        background-image: url("https://eco-cdn.iqpc.com/eco/images/channel_content/images/ai_driven_disease_discovery6MyBzIfZChVeWaV6W7B6lxHmKRR88L6FoUbHaUKZ.webp");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }

    /* Optional: Make content readable */
    .block-container {
        background-color: rgba(255, 255, 255, 0.85);
        padding: 2rem;
        border-radius: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True
)