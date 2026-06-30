import streamlit as st
import pdfplumber
import re
import nltk
import joblib
import matplotlib.pyplot as plt
import requests

from fpdf import FPDF
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from streamlit_lottie import st_lottie

# Download stopwords
nltk.download('stopwords')

# Page Configuration
st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="📄",
    layout="wide"
)

# =========================
# CUSTOM 3D LOGIN UI
# =========================

# Session State
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# Load Lottie Animation
def load_lottie(url):

    r = requests.get(url)

    if r.status_code != 200:
        return None

    return r.json()

# AI Animation
lottie_ai = load_lottie(
    "https://assets9.lottiefiles.com/packages/lf20_kyu7xb1v.json"
)

# Custom CSS
st.markdown(
    """
    <style>

    .stApp {
        background: linear-gradient(
            135deg,
            #0f172a,
            #111827,
            #1e293b
        );
    }

    .main-title {
        text-align: center;
        font-size: 60px;
        font-weight: bold;
        background: linear-gradient(
            90deg,
            #00F5A0,
            #00D9F5,
            #A855F7
        );
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: glow 3s infinite alternate;
        margin-top: -20px;
    }

    @keyframes glow {

        from {
            text-shadow: 0 0 20px #00F5A0;
        }

        to {
            text-shadow: 0 0 40px #A855F7;
        }
    }

    .sub-title {
        text-align: center;
        color: white;
        font-size: 24px;
        margin-bottom: 20px;
    }

    .login-box {
        background: rgba(255,255,255,0.08);
        padding: 40px;
        border-radius: 20px;
        backdrop-filter: blur(15px);
        border: 1px solid rgba(255,255,255,0.1);
        box-shadow: 0px 0px 30px rgba(0,255,170,0.2);
    }

    div.stButton > button {
        width: 100%;
        background-color: #00F5A0;
        color: black;
        font-size: 18px;
        font-weight: bold;
        border-radius: 10px;
        border: none;
        height: 50px;
    }

    div.stButton > button:hover {
        background-color: #00D9F5;
        color: black;
    }

    div.stDownloadButton > button {
        background-color: #00F5A0;
        color: black;
        border-radius: 10px;
        border: none;
        font-weight: bold;
    }

    label {
        color: white !important;
        font-size: 16px !important;
    }

    h1, h2, h3, h4 {
        color: #00FFAA;
    }

    div[data-testid="metric-container"] {
        background-color: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.1);
        padding: 15px;
        border-radius: 15px;
        backdrop-filter: blur(10px);
    }

    </style>
    """,
    unsafe_allow_html=True
)

# Login Screen
if not st.session_state.logged_in:

    # Animation
    st_lottie(
        lottie_ai,
        speed=1,
        height=250,
        key="ai_animation"
    )

    # 3D Project Title
    st.markdown(
        """
        <div class='main-title'>
            AI Resume Screening System
        </div>
        """,
        unsafe_allow_html=True
    )

    # Subtitle
    st.markdown(
        """
        <div class='sub-title'>
            Smart ATS Resume Analyzer using AI & NLP
        </div>
        """,
        unsafe_allow_html=True
    )

    # Center Layout
    col1, col2, col3 = st.columns([1,2,1])

    with col2:

        st.markdown("<div class='login-box'>", unsafe_allow_html=True)

        st.subheader("🔐 Login")

        username = st.text_input("Username")

        password = st.text_input(
            "Password",
            type="password"
        )

        if st.button("Login"):

            if username == "admin" and password == "1234":

                st.session_state.logged_in = True

                st.success("Login Successful")

                st.rerun()

            else:

                st.error("Invalid Username or Password")

        st.markdown("</div>", unsafe_allow_html=True)

    st.stop()

# Load Semantic AI Model
model_bert = SentenceTransformer('all-MiniLM-L6-v2')

# Load ML Models
model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')
encoder = joblib.load('encoder.pkl')

# Main Heading
st.markdown(
    "<h1 style='text-align: center;'>📄 AI Resume Screening System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<h4 style='text-align: center;'>Smart ATS Resume Analyzer using AI & NLP</h4>",
    unsafe_allow_html=True
)

# Sidebar
st.sidebar.title("Navigation")

st.sidebar.info(
    """
    AI Resume Screening System

    Features:
    ✅ Semantic AI Matching
    ✅ ATS Resume Score
    ✅ Skill Gap Analysis
    ✅ Resume Category Prediction
    ✅ AI Suggestions
    ✅ Resume Ranking System
    ✅ Analytics Dashboard
    ✅ Downloadable PDF Report
    """
)

# Upload Multiple Resumes
uploaded_files = st.file_uploader(
    "Upload Resume PDFs",
    type=['pdf'],
    accept_multiple_files=True
)

# Job Description
job_description = st.text_area(
    "Enter Job Description"
)

# Extract Text from PDF
def extract_text_from_pdf(pdf_file):

    text = ""

    with pdfplumber.open(pdf_file) as pdf:

        for page in pdf.pages:

            extracted = page.extract_text()

            if extracted:
                text += extracted

    return text

# Clean Text
def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z0-9 ]', '', text)

    stop_words = set(stopwords.words('english'))

    words = text.split()

    cleaned_words = []

    for word in words:

        if word not in stop_words:
            cleaned_words.append(word)

    cleaned_text = " ".join(cleaned_words)

    return cleaned_text

# Generate PDF Report
def generate_pdf(
    file_name,
    category,
    match_percentage,
    ats_score,
    matched_skills,
    missing_skills
):

    pdf = FPDF()

    pdf.add_page()

    pdf.set_font("Arial", size=16)

    pdf.cell(
        200,
        10,
        txt="AI Resume Screening Report",
        ln=True,
        align='C'
    )

    pdf.ln(10)

    pdf.set_font("Arial", size=12)

    pdf.cell(
        200,
        10,
        txt=f"Resume: {file_name}",
        ln=True
    )

    pdf.cell(
        200,
        10,
        txt=f"Predicted Category: {category}",
        ln=True
    )

    pdf.cell(
        200,
        10,
        txt=f"Resume Match: {match_percentage}%",
        ln=True
    )

    pdf.cell(
        200,
        10,
        txt=f"ATS Score: {ats_score}/100",
        ln=True
    )

    pdf.ln(5)

    pdf.cell(
        200,
        10,
        txt="Matched Skills:",
        ln=True
    )

    for skill in matched_skills:

        pdf.cell(
            200,
            10,
            txt=f"- {skill}",
            ln=True
        )

    pdf.ln(5)

    pdf.cell(
        200,
        10,
        txt="Missing Skills:",
        ln=True
    )

    for skill in missing_skills:

        pdf.cell(
            200,
            10,
            txt=f"- {skill}",
            ln=True
        )

    pdf.output(f"{file_name}_report.pdf")

# Main Logic
if uploaded_files and job_description:

    results = []

    for uploaded_file in uploaded_files:

        # Extract Resume Text
        resume_text = extract_text_from_pdf(uploaded_file)

        # Clean Text
        cleaned_resume = clean_text(resume_text)

        cleaned_job = clean_text(job_description)

        # Semantic AI Matching
        resume_embedding = model_bert.encode([cleaned_resume])

        job_embedding = model_bert.encode([cleaned_job])

        similarity = cosine_similarity(
            resume_embedding,
            job_embedding
        )[0][0]

        match_percentage = round(similarity * 100, 2)

        # Category Prediction
        resume_vector = vectorizer.transform([cleaned_resume])

        prediction = model.predict(resume_vector)

        predicted_category = encoder.inverse_transform(prediction)

        # Skills Database
        skills = [
            "python",
            "machine learning",
            "data analysis",
            "pandas",
            "numpy",
            "scikitlearn",
            "sql",
            "html",
            "css",
            "xgboost",
            "deep learning",
            "tensorflow",
            "pytorch",
            "nlp",
            "streamlit",
            "power bi",
            "excel"
        ]

        matched_skills = []
        missing_skills = []

        # Skill Matching
        for skill in skills:

            if skill in cleaned_resume:
                matched_skills.append(skill)
            else:
                missing_skills.append(skill)

        # ATS Score
        ats_score = round(
            (match_percentage * 0.6) +
            ((len(matched_skills) / len(skills)) * 40),
            2
        )

        # Store Results
        results.append({
            "Resume Name": uploaded_file.name,
            "Match %": match_percentage,
            "Predicted Category": predicted_category[0]
        })

        # Resume Card
        st.markdown("---")

        st.subheader(f"📄 {uploaded_file.name}")

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Predicted Job Category")

            st.success(predicted_category[0])

            st.metric(
                label="Resume Match",
                value=f"{match_percentage}%"
            )

            st.progress(int(match_percentage))

            if match_percentage >= 75:
                st.success("Excellent Resume Match")

            elif match_percentage >= 50:
                st.warning("Good Resume Match")

            else:
                st.error("Low Resume Match")

        with col2:

            st.metric(
                label="ATS Resume Score",
                value=f"{ats_score}/100"
            )

            st.progress(int(ats_score))

        # Resume Text
        st.subheader("Cleaned Resume Text")

        st.write(cleaned_resume)

        # Matched Skills
        st.subheader("Matched Skills")

        for skill in matched_skills:
            st.success(f"✅ {skill}")

        # Missing Skills
        st.subheader("Missing Skills")

        for skill in missing_skills:
            st.error(f"❌ {skill}")

        # Pie Chart
        st.subheader("Skill Analytics")

        labels = [
            "Matched Skills",
            "Missing Skills"
        ]

        sizes = [
            len(matched_skills),
            len(missing_skills)
        ]

        fig, ax = plt.subplots()

        ax.pie(
            sizes,
            labels=labels,
            autopct='%1.1f%%',
            startangle=90
        )

        ax.axis('equal')

        st.pyplot(fig)

        # AI Summary
        st.subheader("AI Generated Resume Summary")

        summary = f"""
        Candidate is interested in
        {predicted_category[0]} domain.

        Resume match score is
        {match_percentage}% with ATS score
        {ats_score}/100.

        Skills detected:
        {', '.join(matched_skills[:5])}
        """

        st.info(summary)

        # Suggestions
        st.subheader("AI Resume Improvement Suggestions")

        suggestions = []

        if "deep learning" not in cleaned_resume:
            suggestions.append("Add Deep Learning skill")

        if "tensorflow" not in cleaned_resume:
            suggestions.append("Learn and add TensorFlow")

        if "pytorch" not in cleaned_resume:
            suggestions.append("Add PyTorch knowledge")

        if "internship" not in cleaned_resume:
            suggestions.append("Add internship experience")

        if len(cleaned_resume.split()) < 100:
            suggestions.append("Resume content is too short")

        if suggestions:

            for suggestion in suggestions:
                st.warning(f"⚡ {suggestion}")

        else:
            st.success("Your resume looks strong")

        # Generate PDF
        generate_pdf(
            uploaded_file.name,
            predicted_category[0],
            match_percentage,
            ats_score,
            matched_skills,
            missing_skills
        )

        # Download PDF Button
        pdf_file_name = f"{uploaded_file.name}_report.pdf"

        with open(pdf_file_name, "rb") as file:

            st.download_button(
                label="📥 Download Resume Report",
                data=file,
                file_name=pdf_file_name,
                mime="application/pdf",
                key=f"{uploaded_file.name}_{match_percentage}"
            )

    # Resume Rankings
    results = sorted(
        results,
        key=lambda x: x["Match %"],
        reverse=True
    )

    st.markdown("---")

    st.subheader("🏆 Resume Rankings")

    rank = 1

    for result in results:

        st.success(
            f"#{rank} {result['Resume Name']} "
            f"→ {result['Match %']}% "
            f"({result['Predicted Category']})"
        )

        rank += 1