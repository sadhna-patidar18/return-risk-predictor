import streamlit as st
import requests

# Page config
st.set_page_config(
    page_title="Return Risk Predictor",
    page_icon="🛍️",
    layout="centered"
)

# Title
st.title("🛍️ Return Risk Predictor")
st.markdown("*Inspired by Myntra's arXiv:1906.12128*")
st.divider()

# Input form
st.subheader("Customer & Item Details")

col1, col2 = st.columns(2)

with col1:
    size                 = st.number_input("Item Size",                         min_value=0,   max_value=60,  value=14,  step=1)
    age                  = st.number_input("Customer Age",                       min_value=18,  max_value=80,  value=28,  step=1)
    weight               = st.number_input("Customer Weight (lbs)",              min_value=80,  max_value=300, value=137, step=1)
    bust_size            = st.number_input("Bust Size (inches)",                 min_value=28,  max_value=60,  value=34,  step=1)
    customer_return_rate = st.number_input("Customer Return Rate (0.0 to 1.0)", min_value=0.0, max_value=1.0, value=0.26, step=0.01)
    size_deviation       = st.number_input("Size Deviation",                     min_value=0,   max_value=20,  value=0,   step=1)

with col2:
    category_return_rate = st.number_input("Category Return Rate (0.0 to 1.0)", min_value=0.0, max_value=1.0, value=0.28, step=0.01)
    item_return_rate     = st.number_input("Item Return Rate (0.0 to 1.0)",     min_value=0.0, max_value=1.0, value=0.25, step=0.01)
    body_type_encoded    = st.selectbox("Body Type",
                            options=[0,1,2,3,4,5,6,7],
                            format_func=lambda x: {
                                0:"Hourglass", 1:"Straight & Narrow",
                                2:"Pear", 3:"Athletic", 4:"Full Bust",
                                5:"Apple", 6:"Petite", 7:"Tall"
                            }[x])
    rented_for_encoded   = st.selectbox("Rented For",
                            options=[0,1,2,3,4,5,6,7],
                            format_func=lambda x: {
                                0:"Vacation", 1:"Other", 2:"Wedding",
                                3:"Party", 4:"Formal Affair", 5:"Work",
                                6:"Date", 7:"Everyday"
                            }[x])

# Auto calculate size_risk
size_risk = 2 if size > 20 else (1 if size >= 8 else 0)
st.info(f"Size Risk: {size_risk} (auto-calculated from size)")

st.divider()

# Predict button
if st.button("🔮 Predict Return Risk", use_container_width=True):

    # Build payload
    payload = {
        "size":                 float(size),
        "age":                  float(age),
        "weight":               float(weight),
        "bust_size":            float(bust_size),
        "customer_return_rate": float(customer_return_rate),
        "category_return_rate": float(category_return_rate),
        "item_return_rate":     float(item_return_rate),
        "size_deviation":       float(size_deviation),
        "size_risk":            float(size_risk),
        "body_type_encoded":    float(body_type_encoded),
        "rented_for_encoded":   float(rented_for_encoded)
    }

    # Debug
    st.write("📤 Sending to API:", payload)

    try:
        response = requests.post("http://localhost:8000/predict", json=payload)
        result   = response.json()

        prob       = result['return_probability']
        risk_level = result['risk_level']

        # Show result
        st.divider()
        st.subheader("Prediction Result")

        # Risk color
        if risk_level == "HIGH":
            st.error(f"🔴 HIGH RISK — {prob*100:.1f}% chance of return")
        elif risk_level == "MEDIUM":
            st.warning(f"🟡 MEDIUM RISK — {prob*100:.1f}% chance of return")
        else:
            st.success(f"🟢 LOW RISK — {prob*100:.1f}% chance of return")

        # Progress bar
        st.progress(prob)

        # Metrics
        col1, col2, col3 = st.columns(3)
        col1.metric("Return Probability", f"{prob*100:.1f}%")
        col2.metric("Risk Level",         risk_level)
        col3.metric("Prediction",         "Will Return" if result['prediction'] == 1 else "Will Keep")

        # Business insight
        st.divider()
        st.subheader("💡 Business Insight")

        if risk_level == "HIGH":
            st.write("⚠️ High return risk detected!")
            st.write("→ Show size guide before checkout")
            st.write("→ Suggest similar lower-risk items")
            st.write("→ Add fit guarantee messaging")
        elif risk_level == "MEDIUM":
            st.write("⚠️ Medium return risk detected!")
            st.write("→ Show customer reviews about fit")
            st.write("→ Display size chart prominently")
        else:
            st.write("✅ Low return risk!")
            st.write("→ No intervention needed")
            st.write("→ Customer likely to keep item")

    except Exception as e:
        st.error(f"API Error: {e}")
        st.info("Make sure FastAPI is running on port 8000!")