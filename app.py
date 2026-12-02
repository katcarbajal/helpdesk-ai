
import streamlit as st
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="HelpDesk AI", page_icon="💻")

st.title("HelpDesk AI")

st.write(
    "This app uses machine learning to sort support requests "
    "into Technology, Billing, or Account Access."
)

st.divider()

# Find and load the existing CSV file
DATA_FILE = Path(__file__).parent / "tickets.csv"

if not DATA_FILE.exists():
    st.error("tickets.csv is missing. Put it in the same folder as app.py.")
    st.stop()

try:
    csv_contents = DATA_FILE.read_bytes()
    df = pd.read_csv(DATA_FILE)
except Exception:
    st.error("There was a problem reading tickets.csv.")
    st.stop()

# Check required columns
if not all(col in df.columns for col in ["request", "category"]):
    st.error("Your CSV needs request and category columns.")
    st.stop()

# Check for missing or blank values
if df[["request", "category"]].isna().any().any():
    st.error("Your CSV has missing values. Please check the data.")
    st.stop()

if df[["request", "category"]].astype(str).apply(
    lambda col: col.str.strip().eq("")
).any().any():
    st.error("Your CSV has blank values. Please check the data.")
    st.stop()

# Check exact dataset counts
expected = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

counts = df["category"].value_counts().to_dict()

if len(df) != 90 or counts != expected:
    st.error(
        "Invalid dataset. You need exactly 90 requests: "
        "30 Technology, 30 Billing, and 30 Account Access."
    )
    st.stop()


# Train and evaluate the model
@st.cache_resource
def train_model(csv_data):

    X = df["request"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


model, accuracy, test_examples = train_model(csv_contents)


# Dataset overview
st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Technology", counts["Technology"])
col2.metric("Billing", counts["Billing"])
col3.metric("Account Access", counts["Account Access"])

st.write(f"Total requests: {len(df)}")


# Model performance
st.subheader("Model Performance")

st.metric("Test Accuracy", f"{accuracy * 100:.1f}%")

st.write(f"Number of test examples: {test_examples}")

st.caption(
    "Accuracy measures performance on fictional test data, "
    "not confidence in an individual prediction."
)

st.divider()


# Classify a new request
st.subheader("Classify a Support Request")

request = st.text_area(
    "Enter your support request:",
    height=150,
    placeholder="My computer keeps freezing..."
)

if st.button("Classify Request", type="primary"):

    if not request.strip():
        st.warning("Please enter a support request first.")

    else:
        prediction = model.predict([request.strip()])[0]

        st.success("Prediction complete!")

        st.subheader("Predicted Category")

        st.markdown(f"### {prediction}")


# Example requests
st.divider()

st.subheader("Example Requests")

st.write("""
- Technology: My laptop keeps freezing.
- Billing: I was charged twice for my subscription.
- Account Access: I forgot my password and cannot sign in.
""")


# How it works
st.divider()

st.subheader("How It Works")

st.write("""
1. The app reads the 90 fictional requests from tickets.csv.
2. The dataset is split into training and testing data.
3. TF-IDF turns words into numerical information.
4. Logistic Regression learns patterns between requests and categories.
5. The model predicts a category for new support requests.
""")

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)
