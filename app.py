import json
import os
from html import escape

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Riskal | Used-vehicle risk screening", page_icon="🚗", layout="wide")

LEVELS = [  # risk, recommended action, buyer strategy, colour
    ("Low risk", "Standard follow-up", "Quick close", "#1f7a4d"),
    ("Medium risk", "Reminder required", "Information-oriented", "#9a6200"),
    ("High risk", "Strong confirmation needed", "Reassurance and negotiation", "#b3362b"),
]

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Elsie:wght@900&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Semi+Condensed:wght@600;700&display=swap');
.stApp, .stApp p, .stApp label, .stApp button, .stApp input {font-family:'Barlow',Arial,sans-serif}
.stApp h1,.stApp h2,.stApp h3 {font-family:'Barlow Semi Condensed','Arial Narrow',sans-serif;color:#10222e}
header[data-testid="stHeader"] {background:transparent}
.block-container {max-width:1120px;padding-top:2.5rem}
html {scroll-behavior:smooth}
.nav {display:flex;justify-content:space-between;align-items:center;gap:1rem;flex-wrap:wrap}
.brand {font:700 1.8rem 'Barlow Semi Condensed',sans-serif}
.nav a {color:#10222e!important;text-decoration:none;margin-left:1.4rem;font-weight:500}
.hero {background:#10222e;color:#fff;border-radius:18px;padding:clamp(1.6rem,5vw,4rem);margin:1rem 0 3rem;display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:2.5rem;align-items:center}
.stApp .hero h1 {color:#fff;font-size:clamp(2.4rem,5vw,4rem);line-height:1.05;padding:0}
.hero p {font-size:1.15rem;color:#d5dee3;margin:1.2rem 0 1.8rem}
.stApp .cta {display:inline-block;background:#f2b134;color:#10222e!important;padding:.8rem 1.5rem;border-radius:8px;font-weight:600;text-decoration:none}
.sample {background:#fff;color:#10222e;border-radius:12px;padding:1.5rem}
.sample b {display:block;font:700 2rem 'Barlow Semi Condensed',sans-serif;color:#9a6200}
.road {height:6px;border-radius:3px;margin:1rem 0;background:repeating-linear-gradient(90deg,#f2b134 0 34px,transparent 34px 54px)}
.cols {display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:2rem;margin-bottom:2.5rem}
.cols h3 {font-size:1.35rem;padding:0 0 .4rem}
.verdict {background:#fff;border:2px solid;border-radius:12px;padding:1.4rem;margin:1rem 0}
.verdict b {display:block;font:700 2.2rem 'Barlow Semi Condensed',sans-serif}
.foot {background:#10222e;color:#d5dee3;border-radius:18px;padding:2rem;margin-top:3rem}
.foot a {color:#f2b134!important}
a:focus-visible {outline:3px solid #f2b134;outline-offset:3px}
/* full-width dark bands */
.stMain {overflow-x:hidden}
.stApp .hero,.stApp .foot {width:100vw;margin-left:calc(50% - 50vw);border-radius:0;box-sizing:border-box;padding-left:max(1.5rem,calc(50vw - 536px));padding-right:max(1.5rem,calc(50vw - 536px))}
.stApp .hero {min-height:min(78vh,680px);align-content:center}
.sample {box-shadow:0 24px 60px rgba(0,0,0,.35)}
.cta {transition:transform .15s}
.cta:hover {transform:translateY(-2px)}
#how > div {border-top:4px solid #f2b134;padding-top:1rem}
@media (prefers-reduced-motion:reduce) {html {scroll-behavior:auto}.cta {transition:none}}
/* one page width for every section */
.stApp [data-testid="stMainBlockContainer"] {max-width:100%!important;padding-left:4vw!important;padding-right:4vw!important}
.stApp .brand {font:900 3.4rem 'Elsie',Georgia,serif;color:#10222e}
.stApp .hero,.stApp .foot {width:calc(100% + 8vw);max-width:none;margin-left:-4vw;padding-left:4vw;padding-right:4vw}
.sample {width:100%;max-width:560px;justify-self:end}
#how {gap:3vw;margin:1rem 0 3.5rem}
#how h3 {font-size:1.8rem}
#how > div, #how p {font-size:1.2rem}
.stApp [data-testid="stTabs"] button p {font-size:1.3rem}
.stApp [data-testid="stForm"] {padding:2.5rem 3vw}
.stApp [data-testid="stWidgetLabel"] p {font-size:1.15rem}
.stApp [data-testid="stFormSubmitButton"] button {padding:.8rem 2.5rem}
@media (max-width:640px) {.stApp .brand {font-size:2.6rem}.sample {justify-self:stretch}}
</style>""", unsafe_allow_html=True)


def html(markup):
    # Join lines so Markdown never turns indented HTML into a code block
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model...")
def load_models():
    import tensorflow as tf
    preprocessor = joblib.load("vehicle_preprocessor.pkl")
    gmm = joblib.load("vehicle_gmm.pkl")
    encoder = tf.keras.models.load_model("vehicle_encoder.h5", compile=False)
    return preprocessor, gmm, encoder


def load_profile():
    """Cluster-to-risk order and training median mileage, written by the notebook."""
    if os.path.exists("cluster_profile.json"):
        with open("cluster_profile.json") as f:
            data = json.load(f)
        return {int(k): v for k, v in data["levels"].items()}, data["median_mileage"]
    return {0: 0, 1: 1, 2: 2}, 12000


html(f"""<div class="nav"><span class="brand">Riskal</span><span>
<a href="#how" target="_self">How it works</a>
<a href="#score" target="_self">Score a vehicle</a></span></div>
<div class="hero"><div>
<h1>Know the risk before you sell the car.</h1>
<p>Riskal screens a used vehicle from its age, mileage, condition and specifications, then suggests how to follow up with the buyer.</p>
<a class="cta" href="#score" target="_self">Score a vehicle</a></div>
<div class="sample">Example result<b>Medium risk</b><div class="road"></div>
Recommended action: reminder required<br>Buyer strategy: information-oriented</div></div>
<div id="how" class="cols">
<div><h3>Describe the vehicle</h3>Enter nine details a seller already has, from mileage to transmission.</div>
<div><h3>Compare it with patterns</h3>An autoencoder and a Gaussian mixture model place it in one of three vehicle groups.</div>
<div><h3>Plan the conversation</h3>Each group comes with a risk level, a next action and a buyer strategy.</div></div>
<div id="score"></div>""")

try:
    preprocessor, gmm, encoder = load_models()
except Exception as error:
    st.error(f"The model could not be loaded. Check that all three model files are in the repository. Details: {error}")
    st.stop()

levels, median_mileage = load_profile()
# Offer exactly the categories the model was trained on
fuels, gears, bodies, sellers = [list(c) for c in preprocessor.named_transformers_["cat"].categories_]

tab_score, tab_file = st.tabs(["Score a vehicle", "Analyse a file"])

with tab_score:
    with st.form("vehicle"):
        left, right = st.columns(2)
        with left:
            vehicle_age = st.slider("Vehicle age (years)", 0, 20, 5)
            mileage = st.number_input("Mileage", min_value=0, value=50000, step=1000)
            owner_count = st.slider("Previous owners", 1, 5, 1)
            engine_hp = st.number_input("Engine horsepower", min_value=1, value=150, step=10)
        with right:
            condition = st.selectbox("Condition", ["Poor", "Fair", "Good", "Excellent"], index=2)
            fuel_type = st.selectbox("Fuel type", fuels)
            transmission = st.selectbox("Transmission", gears)
            body_type = st.selectbox("Body type", bodies)
            seller_type = st.selectbox("Seller type", sellers)
        submitted = st.form_submit_button("Analyse vehicle", type="primary")

    if submitted:
        per_year = mileage / (vehicle_age + 1)
        wear = 0.5 * vehicle_age + 0.3 * per_year + 0.2 * owner_count
        row = pd.DataFrame([{
            "vehicle_age": vehicle_age,
            "mileage_per_year": per_year,
            "price_deviation_ratio": 0.0,  # no price is collected
            "mileage_stress": mileage / (vehicle_age * median_mileage + 1),
            "vehicle_wear_index": wear,
            "engine_hp": engine_hp,
            "condition_score": ["Poor", "Fair", "Good", "Excellent"].index(condition),
            "fuel_type": fuel_type,
            "transmission": transmission,
            "body_type": body_type,
            "seller_type": seller_type,
        }])
        encoded = encoder.predict(preprocessor.transform(row), verbose=0)
        probs = gmm.predict_proba(encoded)[0]
        cluster = int(probs.argmax())
        risk, action, strategy, colour = LEVELS[levels[cluster]]

        html(f"""<div class="verdict" style="border-color:{colour}"><b style="color:{colour}">{escape(risk)}</b>
        Recommended action: <strong>{action}</strong><br>Buyer strategy: <strong>{strategy}</strong></div>""")
        m1, m2, m3 = st.columns(3)
        m1.metric("Vehicle group", f"Cluster {cluster}")
        m2.metric("Group membership", f"{probs[cluster]:.0%}", help="How clearly the vehicle fits this group. This is not accuracy.")
        m3.metric("Wear index", f"{wear:,.1f}")
        st.subheader("Probability by group")
        st.bar_chart(pd.DataFrame({"Probability": probs}, index=[f"Cluster {i}" for i in range(len(probs))]), color="#10222e")

with tab_file:
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception as error:
            st.error(f"That file could not be read as CSV. Details: {error}")
        else:
            st.success(f"Loaded {df.shape[0]:,} rows and {df.shape[1]} columns")
            st.subheader("Preview")
            st.dataframe(df.head())
            st.subheader("Column types")
            st.dataframe(df.dtypes.astype(str).rename("Type"))
            st.subheader("Basic statistics")
            st.dataframe(df.describe())

html(f"""<div class="foot"><div class="cols">
<div><h3 style="color:#fff">Built for</h3>Used-car dealers and private sellers who want a consistent first screening before negotiating.</div>
<div><h3 style="color:#fff">What it is not</h3>A screening aid. It does not replace a mechanical inspection or a title and accident history check.</div>
</div>Riskal</div>""")
