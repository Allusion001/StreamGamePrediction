from datetime import date

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Steam Review Predictor", page_icon="🎮", layout="wide")

# Same reference date used when game_age was computed in the notebook
REFERENCE_DATE = date(2026, 11, 4)


@st.cache_resource
def load_bundle():
    return joblib.load("steam_model.joblib")


bundle = load_bundle()
models = bundle["models"]
features = bundle["features"]

st.title("🎮 Steam Review Predictor")
st.caption(
    "Predicts whether a Steam review is a positive recommendation, based on the game, "
    "the reviewer, and the review's engagement. Trained on a 100,000-review sample of "
    "41 million Steam reviews. Class project demo."
)

tab_predict, tab_results, tab_about = st.tabs(["Predict", "Model results", "About & limitations"])

# ---------------------------------------------------------------- Predict
with tab_predict:
    with st.sidebar:
        st.header("Model settings")
        model_name = st.selectbox("Model", list(models.keys()))
        threshold = st.slider(
            "Decision threshold",
            0.05, 0.95, 0.50, 0.05,
            help="Reviews with a probability at or above this are labelled 'Recommended'. "
                 "Raising it flags more reviews as negative.",
        )
        st.caption(
            "Models were trained with class weighting, so the score is a relative "
            "likelihood, not a calibrated probability."
        )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("Review")
        hours = st.number_input("Hours played by reviewer", 0.0, 10000.0, 20.0, 1.0)
        helpful = st.number_input("Helpful votes", 0, 100000, 0)
        funny = st.number_input("Funny votes", 0, 100000, 0)

    with c2:
        st.subheader("Game")
        release = st.date_input(
            "Release date", value=date(2019, 1, 1),
            min_value=date(1998, 1, 1), max_value=REFERENCE_DATE,
        )
        price_original = st.number_input("Original price ($)", 0.0, 500.0, 29.99, 1.0)
        discount = st.number_input("Discount (%)", 0.0, 100.0, 0.0, 5.0)
        price_final = round(price_original * (1 - discount / 100), 2)
        st.caption(f"Final price: ${price_final:.2f}")
        win = st.checkbox("Windows", True)
        mac = st.checkbox("Mac")
        linux = st.checkbox("Linux")
        steam_deck = st.checkbox("Steam Deck compatible", True)

    with c3:
        st.subheader("Reviewer")
        products = st.number_input("Games owned by reviewer", 0, 50000, 100)
        reviews = st.number_input("Reviews written by reviewer", 0, 50000, 5)

    game_age = (REFERENCE_DATE - release).days / 365

    row = pd.DataFrame([{
        "helpful": helpful,
        "funny": funny,
        "hours": hours,
        "win": int(win),
        "mac": int(mac),
        "linux": int(linux),
        "price_final": price_final,
        "price_original": price_original,
        "discount": discount,
        "steam_deck": int(steam_deck),
        "products": products,
        "reviews": reviews,
        "game_age": game_age,
    }])[features]

    if st.button("Predict", type="primary"):
        p_pos = float(models[model_name].predict_proba(row)[0, 1])
        if p_pos >= threshold:
            st.success(f"👍 Likely a **Recommended** review (score {p_pos:.2f})")
        else:
            st.error(f"👎 Likely a **Not Recommended** review (score {p_pos:.2f})")
        st.progress(min(max(p_pos, 0.0), 1.0))
        st.caption(
            f"Score = model's positive-class output; threshold = {threshold:.2f}. "
            f"Only about 14% of reviews in the data are negative, so most inputs score high."
        )

# ---------------------------------------------------------------- Results
with tab_results:
    st.subheader("Test-set results (20,000 held-out reviews)")
    results = pd.DataFrame({
        "Model": ["Baseline KNN", "Tuned KNN", "Baseline Random Forest",
                  "Tuned Random Forest", "Soft Voting Ensemble"],
        "Accuracy": [0.8449, 0.8462, 0.8064, 0.7288, 0.8290],
        "Balanced Accuracy": [0.5468, 0.5500, 0.6811, 0.6921, 0.6532],
        "Negative Recall": [0.1309, 0.1365, 0.5062, 0.6409, 0.4078],
        "Negative Precision": [0.3677, 0.3813, 0.3674, 0.2920, 0.3992],
        "Negative F1": [0.1930, 0.2010, 0.4258, 0.4012, 0.4034],
    })
    st.dataframe(results, hide_index=True, use_container_width=True)
    st.bar_chart(results.set_index("Model")[["Balanced Accuracy", "Negative Recall"]])
    st.info(
        "85.8% of reviews are positive, so always predicting 'Recommended' scores 85.8% "
        "accuracy but only 0.50 balanced accuracy. Balanced accuracy is the main metric here."
    )

    st.subheader("What drives the tuned Random Forest")
    try:
        rf = models["Tuned Random Forest"].named_steps["model"]
        imp = pd.Series(rf.feature_importances_, index=features).sort_values()
        st.bar_chart(imp, horizontal=True)
    except Exception:
        st.caption("Feature importances are not available for this model file.")

# ---------------------------------------------------------------- About
with tab_about:
    st.markdown(
        """
**Pipeline:** four Steam files merged (users, games, recommendations, metadata) → 100,000-row
random sample → KNN, Random Forest, PCA, K-Means → randomized cross-validated tuning
(balanced accuracy) → soft voting ensemble.

**Limitations**
- The model predicts whether a *review* is positive. It does not recommend games to a user,
  so this is not a real recommendation system.
- `helpful` and `funny` votes only exist after a review is posted, so they would not be
  available at prediction time in a real deployment.
- Only 8 and 10 random hyperparameter combinations were searched, with 3-fold CV.
- Trained on 100,000 of 41 million reviews.
- Negative-class performance is modest (best balanced accuracy 0.69), so treat outputs as a
  demonstration, not a decision tool.

**Future work:** threshold tuning, SMOTE, boosting models, review-text features, user-history
features, and removing post-posting features.
"""
    )
