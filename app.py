
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Hospital Readmission Prediction",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 30-Day Hospital Readmission Prediction")

st.write(
    "Academic machine learning project using "
    "Logistic Regression, KNN and Decision Tree."
)

# Load saved models
@st.cache_resource
def load_models():
    lr_model = joblib.load("models/logistic_regression.pkl")
    knn_model = joblib.load("models/knn_model.pkl")
    dt_model = joblib.load("models/decision_tree.pkl")
    preprocessor = joblib.load("models/preprocessor.pkl")

    return lr_model, knn_model, dt_model, preprocessor


try:
    lr_model, knn_model, dt_model, preprocessor = load_models()
    st.success("All models loaded successfully!")

except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()


# Upload CSV file
st.subheader("Upload Patient Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.write("Uploaded dataset preview:")
    st.dataframe(df.head())

    if st.button("Predict Readmission"):

        try:
            # Copy uploaded data
            data = df.copy()

            # Replace '?' with missing values
            data = data.replace("?", np.nan)

            # Remove weight column
            data = data.drop(
                columns=["weight"],
                errors="ignore"
            )

            # Fill missing test results
            for col in ["max_glu_serum", "A1Cresult"]:
                if col in data.columns:
                    data[col] = data[col].fillna("Not tested")

            # Fill missing categorical values
            missing_columns = [
                "medical_specialty",
                "payer_code",
                "race",
                "diag_1",
                "diag_2",
                "diag_3"
            ]

            for col in missing_columns:
                if col in data.columns:
                    data[col] = data[col].fillna("Unknown")

            # Remove target and identifier columns
            drop_columns = [
                "readmitted",
                "readmit_30",
                "encounter_id",
                "patient_nbr"
            ]

            X = data.drop(
                columns=drop_columns,
                errors="ignore"
            )

            # Check expected features
            expected_columns = list(
                preprocessor.feature_names_in_
            )

            missing_features = [
                col for col in expected_columns
                if col not in X.columns
            ]

            extra_features = [
                col for col in X.columns
                if col not in expected_columns
            ]

            if missing_features or extra_features:
                st.error(
                    "Uploaded CSV does not match the "
                    "model's expected input features."
                )

                if missing_features:
                    st.write("Missing columns:", missing_features)

                if extra_features:
                    st.write("Unexpected columns:", extra_features)

                st.stop()

            # Arrange columns in original training order
            X = X[expected_columns].copy()

            # Get numerical and categorical columns
            numeric_columns = list(
                preprocessor.transformers_[0][2]
            )

            categorical_columns = list(
                preprocessor.transformers_[1][2]
            )

            # Convert numerical columns
            for col in numeric_columns:
                X[col] = pd.to_numeric(
                    X[col],
                    errors="coerce"
                )

            # Check missing numerical values
            if X[numeric_columns].isnull().any().any():
                st.error(
                    "Numerical columns contain missing "
                    "or invalid values."
                )
                st.stop()

            # Convert categorical columns to text
            for col in categorical_columns:
                X[col] = X[col].fillna("Unknown").astype(str)

            # Apply saved preprocessing
            X_processed = preprocessor.transform(X)

            # Generate predictions
            lr_predictions = lr_model.predict(X_processed)
            knn_predictions = knn_model.predict(X_processed)
            dt_predictions = dt_model.predict(X_processed)

            # Create results
            results = pd.DataFrame({
                "Logistic Regression": lr_predictions,
                "KNN": knn_predictions,
                "Decision Tree": dt_predictions
            })

            # Display results
            results_display = results.replace({
                0: "Not Readmitted",
                1: "Readmitted"
            })

            st.subheader("Prediction Results")

            st.dataframe(
                results_display,
                use_container_width=True
            )

            # Download results
            csv_results = results_display.to_csv(index=False)

            st.download_button(
                label="Download Predictions",
                data=csv_results,
                file_name="readmission_predictions.csv",
                mime="text/csv"
            )

            st.success("Predictions generated successfully!")

        except Exception as e:
            st.error(f"Prediction error: {e}")


# Important disclaimer
st.warning(
    "Important: This is an academic prototype. "
    "Its predictions are not medically validated and "
    "must not be used for clinical decisions. "
    "A 'Not Readmitted' prediction does not guarantee "
    "that readmission will not occur."
)
