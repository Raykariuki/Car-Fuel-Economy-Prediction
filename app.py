import streamlit as st
import pandas as pd
import joblib
import os

# =========================================
# 1. PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Car Fuel Economy Predictor",
    layout="wide"
)

st.title("Car Fuel Economy and Efficiency Prediction")

st.write(
    "This application uses Machine Learning to predict "
    "fuel economy, classify vehicle efficiency, and group "
    "vehicles using clustering."
)

st.divider()


# =========================================
# 2. LOAD TRAINED MODELS
# =========================================

MODEL_DIR = "models"


@st.cache_resource
def load_models():

    regression_model = joblib.load(
        os.path.join(MODEL_DIR, "linear_regression_model.pkl")
    )

    classification_model = joblib.load(
        os.path.join(MODEL_DIR, "decision_tree_classifier.pkl")
    )

    clustering_scaler = joblib.load(
        os.path.join(MODEL_DIR, "clustering_scaler.pkl")
    )

    clustering_model = joblib.load(
        os.path.join(MODEL_DIR, "kmeans_clustering_model.pkl")
    )

    return (
        regression_model,
        classification_model,
        clustering_scaler,
        clustering_model
    )


try:
    (
        regression_model,
        classification_model,
        clustering_scaler,
        clustering_model
    ) = load_models()

    st.success("All machine learning models loaded successfully!")

except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()


# =========================================
# 3. VEHICLE INPUT SECTION
# =========================================

st.header("Enter Vehicle Specifications")

st.write("Enter the specifications of the vehicle you want to test.")

col1, col2 = st.columns(2)

with col1:

    cylinders = st.number_input(
        "Cylinders",
        min_value=3,
        max_value=12,
        value=4,
        step=1
    )

    displacement = st.number_input(
        "Displacement",
        min_value=0.0,
        value=120.0,
        step=1.0
    )

    horsepower = st.number_input(
        "Horsepower",
        min_value=0.0,
        value=90.0,
        step=1.0
    )

    weight = st.number_input(
        "Weight",
        min_value=0.0,
        value=2500.0,
        step=10.0
    )


with col2:

    acceleration = st.number_input(
        "Acceleration",
        min_value=0.0,
        value=15.0,
        step=0.5
    )

    model_year = st.number_input(
        "Model Year",
        min_value=70,
        max_value=99,
        value=80,
        step=1
    )

    origin = st.selectbox(
        "Vehicle Origin",
        options=[1, 2, 3],
        format_func=lambda x: {
            1: "USA",
            2: "Europe",
            3: "Japan"
        }[x]
    )


st.divider()


# =========================================
# 4. RUN PREDICTIONS
# =========================================

if st.button("Predict Vehicle Performance", type="primary"):

    # Seven features for regression and classification

    input_data = pd.DataFrame([{
        "cylinders": cylinders,
        "displacement": displacement,
        "horsepower": horsepower,
        "weight": weight,
        "acceleration": acceleration,
        "model_year": model_year,
        "origin": origin
    }])

    # Six features for clustering

    clustering_input = pd.DataFrame([{
        "cylinders": cylinders,
        "displacement": displacement,
        "horsepower": horsepower,
        "weight": weight,
        "acceleration": acceleration,
        "model_year": model_year
    }])

    try:

        # ---------------------------------
        # MODEL 1: LINEAR REGRESSION
        # ---------------------------------

        mpg_prediction = regression_model.predict(
            input_data
        )[0]


        # ---------------------------------
        # MODEL 2: DECISION TREE
        # ---------------------------------

        class_prediction = classification_model.predict(
            input_data
        )[0]


        # ---------------------------------
        # MODEL 3: K-MEANS CLUSTERING
        # ---------------------------------

        scaled_data = clustering_scaler.transform(
            clustering_input
        )

        cluster_prediction = clustering_model.predict(
            scaled_data
        )[0]


        # =================================
        # 5. DISPLAY RESULTS
        # =================================

        st.divider()

        st.header("Prediction Results")

        result1, result2, result3 = st.columns(3)

        with result1:
            st.metric(
                "Predicted Fuel Economy",
                f"{mpg_prediction:.2f} MPG"
            )

        with result2:
            st.metric(
                "Efficiency Classification",
                str(class_prediction)
            )

        with result3:
            st.metric(
                "Vehicle Cluster",
                f"Cluster {cluster_prediction}"
            )


        st.success("All predictions completed successfully!")


        # =================================
        # 6. VEHICLE DETAILS
        # =================================

        st.subheader("Vehicle Information")

        st.dataframe(
            input_data,
            use_container_width=True
        )


        # =================================
        # 7. PREDICTION SUMMARY
        # =================================

        st.subheader("Prediction Summary")

        st.write(f"**Fuel Economy:** {mpg_prediction:.2f} MPG")

        st.write(f"**Classification:** {class_prediction}")

        st.write(f"**Cluster Assignment:** Cluster {cluster_prediction}")

        st.info(
            "The results were generated using Linear Regression, "
            "Decision Tree Classification, and K-Means Clustering."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")


# =========================================
# 8. FOOTER
# =========================================
st.divider()
st.caption("Machine Learning Final Project")