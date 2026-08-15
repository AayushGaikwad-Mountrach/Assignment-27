
import streamlit as st
import numpy as np
import joblib


# ============================================================
# LOAD SAVED MODELS
# ============================================================

wine_scaler = joblib.load(
    "wine_scaler.pkl"
)

wine_dbscan = joblib.load(
    "wine_dbscan.pkl"
)

wine_pca = joblib.load(
    "wine_pca.pkl"
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DBSCAN Wine Clustering",
    layout="centered"
)


# ============================================================
# TITLE
# ============================================================

st.title("🍷 Wine Dataset - DBSCAN Clustering")

st.write(
    "Enter wine feature values to obtain "
    "a DBSCAN cluster prediction."
)


st.info(
    "This application demonstrates DBSCAN "
    "clustering with PCA preprocessing."
)


# ============================================================
# INPUTS
# ============================================================

alcohol = st.number_input(
    "Alcohol",
    value=13.0
)

malic_acid = st.number_input(
    "Malic Acid",
    value=2.0
)

ash = st.number_input(
    "Ash",
    value=2.3
)

alcalinity = st.number_input(
    "Alcalinity of Ash",
    value=20.0
)

magnesium = st.number_input(
    "Magnesium",
    value=100.0
)

total_phenols = st.number_input(
    "Total Phenols",
    value=2.0
)

flavanoids = st.number_input(
    "Flavanoids",
    value=2.0
)

nonflavanoid_phenols = st.number_input(
    "Nonflavanoid Phenols",
    value=0.3
)

proanthocyanins = st.number_input(
    "Proanthocyanins",
    value=1.5
)

color_intensity = st.number_input(
    "Color Intensity",
    value=5.0
)

hue = st.number_input(
    "Hue",
    value=1.0
)

od280 = st.number_input(
    "OD280/OD315",
    value=2.5
)

proline = st.number_input(
    "Proline",
    value=750.0
)


# ============================================================
# PREDICTION
# ============================================================

if st.button("Predict Cluster"):

    input_data = np.array([[
        alcohol,
        malic_acid,
        ash,
        alcalinity,
        magnesium,
        total_phenols,
        flavanoids,
        nonflavanoid_phenols,
        proanthocyanins,
        color_intensity,
        hue,
        od280,
        proline
    ]])


    # Scale input
    input_scaled = wine_scaler.transform(
        input_data
    )


    # DBSCAN prediction
    # DBSCAN does not have a normal predict()
    # method, so we compare the new point to
    # the fitted core samples.

    distances = np.linalg.norm(
        wine_dbscan.components_ - input_scaled,
        axis=1
    )


    if len(distances) == 0:

        cluster = -1

    else:

        nearest_index = np.argmin(
            distances
        )

        nearest_core_label = (
            wine_dbscan.labels_[
                wine_dbscan.core_sample_indices_[
                    nearest_index
                ]
            ]
        )

        if distances[nearest_index] <= wine_dbscan.eps:

            cluster = nearest_core_label

        else:

            cluster = -1


    if cluster == -1:

        st.warning(
            "The input point is classified as noise."
        )

    else:

        st.success(
            f"Predicted DBSCAN Cluster: {cluster}"
        )


    # PCA transformation
    pca_result = wine_pca.transform(
        input_scaled
    )


    st.write(
        "PCA Component 1:",
        round(float(pca_result[0][0]), 4)
    )

    st.write(
        "PCA Component 2:",
        round(float(pca_result[0][1]), 4)
    )
