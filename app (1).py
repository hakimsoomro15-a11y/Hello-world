import streamlit as st
import numpy as np
import joblib
import os

# -----------------------------
# Load model & scaler safely
# -----------------------------
MODEL_PATH = "scholarship_model.pkl"
SCALER_PATH = "scaler.pkl"

if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
else:
    st.error("❌ Model or scaler file not found! Make sure 'scholarship_model.pkl' and 'scaler.pkl' exist.")
    st.stop()  # Stop the app if files are missing

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Scholarship Eligibility Predictor",
    layout="centered",
    page_icon="🎓"
)

# -----------------------------
# Custom CSS for styling
# -----------------------------
st.markdown("""
<style>
/* Background Gradient */
.stApp {
    background: linear-gradient(135deg, #f0f7ff, #fff0f8, #fffbe6);
    font-family: 'Segoe UI', sans-serif;
}

/* Main content cards */
div.stExpander {
    background: rgba(255,255,255,0.95);
    border-radius: 20px;
    padding: 20px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    margin-bottom: 20px;
    transition: transform 0.3s;
}
div.stExpander:hover {
    transform: scale(1.02);
}

/* Headings */
h1, h2, h3, h4 {
    color: #3b5bdb;
    font-weight: 700;
}
h1 {
    text-align: center;
    font-size: 38px;
}
h3 {
    border-left: 5px solid #748ffc;
    padding-left: 12px;
}

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg, #ff7eb9, #ff758c);
    color: white;
    font-size: 18px;
    font-weight: 600;
    border-radius: 14px;
    padding: 12px;
    width: 100%;
    transition: 0.3s;
}
.stButton>button:hover {
    background: linear-gradient(90deg,#ff5fa2,#ff3a7e);
    transform: scale(1.05);
    box-shadow: 0px 8px 20px rgba(255,95,162,0.4);
}

/* Input fields & dropdowns */
input, textarea, select {
    border-radius: 12px !important;
    border: 1px solid #ffb6c1 !important;
    padding: 8px !important;
}

/* Success / error messages */
.stSuccess {
    border-radius: 12px;
    background-color: #e6fcf5;
}
.stError {
    border-radius: 12px;
    background-color: #fff0f0;
}

/* Multiselect tags */
.css-1n76uvr-MultiSelect, .css-1wa3eu0-placeholder {
    color: #ff4da6;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Title
# -----------------------------
st.title("🎓 Foreign Scholarship Eligibility Predictor")
st.markdown("<p style='text-align:center; color:#555;'>Check your eligibility for foreign scholarships with a few inputs!</p>", unsafe_allow_html=True)

# -----------------------------
# About Section
# -----------------------------
st.subheader("📘 About This Scholarship")
with st.expander("Click here to read about the scholarship program"):
    st.markdown("""
Welcome to the *Foreign Scholarship Eligibility Predictor*!  

**Scholarship Highlights:**  
- Fully covers tuition & living expenses  
- Recognizes academic merit and leadership  
- Requires transcripts, SOP, recommendation letters
""")

# -----------------------------
# Scholarship Highlights
# -----------------------------
st.subheader("✨ Scholarship Highlights & Perks")
highlights = [
    ("Fully Funded", "Covers tuition, living, and travel expenses", "#ff7eb9", "#ff758c"),
    ("International Exposure", "Study at top universities abroad", "#ffca7b", "#ff8c42"),
    ("Merit Recognition", "Rewarding academic excellence and leadership", "#7afcff", "#00c0ff"),
    ("Career & Mentorship Support", "Guidance for internships, research, and career development", "#c17cff", "#ff77e9")
]

for title, desc, c1, c2 in highlights:
    st.markdown(f'''
    <div style="border-radius:15px;padding:18px;margin-bottom:12px;background:linear-gradient(90deg,{c1},{c2});color:white;">
        <h4>{title}</h4>
        <p>{desc}</p>
    </div>
    ''', unsafe_allow_html=True)

# -----------------------------
# Eligibility Criteria
# -----------------------------
st.subheader("✅ Eligibility Criteria")
with st.expander("Click here to view the eligibility requirements"):
    st.markdown("""
- Academic Excellence: High GPA and achievements  
- Language Proficiency: IELTS, TOEFL, or PTE  
- Documents: SOP, recommendation letters, transcripts, CV, passport, financials  
- Other: Research/Extracurricular experience, early application
""")

# -----------------------------
# How to Apply
# -----------------------------
st.subheader("📝 How to Apply")
with st.expander("Click here for step-by-step application guidance"):
    st.markdown("""
1. Search scholarship programs  
2. Check eligibility  
3. Prepare documents  
4. Submit applications  
5. Track deadlines
""")

# -----------------------------
# Personal Information
# -----------------------------
st.subheader("👤 Personal Information")
full_name = st.text_input("Full Name")
dob = st.date_input("Date of Birth")
nationality = st.text_input("Nationality")
residency = st.selectbox("Residency Status", ["Resident", "Non-Resident", "Other"])

# -----------------------------
# Academic Background
# -----------------------------
st.subheader("🎓 Academic Background")
hs_gpa = st.slider("High School / Undergraduate GPA", 2.5, 4.0, 3.5, 0.01)
ielts_score = st.slider("IELTS Score", 5.5, 9.0, 7.0, 0.1)

# -----------------------------
# Financial Situation
# -----------------------------
st.subheader("💰 Financial Situation")
family_income = st.number_input("Family Monthly Income (USD)", 2000, 15000, 5000, step=100)

# -----------------------------
# Additional Info
# -----------------------------
st.subheader("📌 Additional Information")
research = st.selectbox("Research Experience", ["No", "Yes"])
extracurricular = st.selectbox("Extracurricular Activities", ["No", "Yes"])
research_val = 1 if research=="Yes" else 0
extra_val = 1 if extracurricular=="Yes" else 0

# -----------------------------
# Check Eligibility
# -----------------------------
st.subheader("🔍 Check Eligibility")
if st.button("Check Eligibility"):
    user_data = np.array([[hs_gpa, ielts_score, family_income, research_val, extra_val]])
    user_data_scaled = scaler.transform(user_data)
    prediction = model.predict(user_data_scaled)
    probability = model.predict_proba(user_data_scaled)[0][1]
    
    if prediction[0]==1:
        st.success(f"🎉 Eligible! Confidence: {probability*100:.2f}%")
    else:
        st.error(f"❌ Not eligible. Confidence: {(1-probability)*100:.2f}%")

# -----------------------------
# Contact Section
# -----------------------------
st.subheader("📞 Contact Us")
with st.expander("Click here for contact info"):
    st.markdown("""
Email: scholarshipsupport@example.com  
Phone: +1-234-567-890  
Website: [www.scholarshipinfo.org](https://www.scholarshipinfo.org)
""")
    name = st.text_input("Your Name")
    email = st.text_input("Your Email")
    message = st.text_area("Your Message")
    if st.button("Send Message"):
        if name and email and message:
            st.success("Thank you! Your message has been sent successfully.")
        else:
            st.error("Please fill out all fields before sending.")
