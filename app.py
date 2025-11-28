import os
import streamlit as st
from dotenv import load_dotenv
from PIL import Image
import google.generativeai as genai
from pdf2image import convert_from_path
import pytesseract # pyright: ignore[reportMissingImports]
import pdfplumber
import requests
from urllib.parse import urlparse
from collections import Counter


# Memuat environment
load_dotenv()

# Konfigurasi dengan Google Gemini AI
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Function untuk extract text dari file PDF
def extract_text_from_pdf(pdf_path):
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text

        if text.strip():
            return text.strip()
    except Exception as e:
        print(f"Direct text extraction failed: {e}")

    print("Falling back to OCR for image-based PDF.")
    try:
        images = convert_from_path(pdf_path)
        for image in images:
            page_text = pytesseract.image_to_string(image)
            text += page_text + "\n"
    except Exception as e:
        print(f"OCR failed: {e}")

    return text.strip()

# Function untuk URL Profil GitHub
def get_github_profile_url(github_url):
    try:
        parsed_url = urlparse(github_url)
        username = parsed_url.path.strip("/").split("/")[0]
        if not username:
            return None
        
        api_url = f"https://api.github.com/users/{username}/repos"
        response = requests.get(api_url)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"Failed to fetch GitHub profile: {e}")
        return None

def analyze_github_profile(github_url):
    """Fetch and analyze GitHub profile data"""
    try:
        parsed_url = urlparse(github_url)
        if parsed_url.netloc != "github.com":
            return {"error": "Invalid GitHub URL."}

        username = parsed_url.path.strip("/").split("/")[0]
        api_url = f"https://api.github.com/users/{username}/repos"

        response = requests.get(api_url)
        if response.status_code != 200:
            return {"error": "Failed to fetch GitHub data."}

        repos = response.json()
        languages = []
        for repo in repos:
            if repo.get("language"):
                languages.append(repo["language"])

        language_count = Counter(languages)
        most_common_languages = language_count.most_common(5)

        analysis = f"**GitHub Profile Analysis for {username}:**\n\n"
        analysis += "**Most Used Languages:**\n"
        for lang, count in most_common_languages:
            analysis += f"- {lang}: {count} repositories\n"

        return analysis
    except Exception as e:
        return {"error": f"Failed to analyze GitHub profile: {e}"}


# Function untuk mendapat respon dari Gemini AI
def analyze_resume(resume_text, job_description, github_url=None):
    if not resume_text:
        return {"error": "Resume text is required for analysis."}
    
    model = genai.GenerativeModel("gemini-2.5-flash")
    
    base_prompt = f"""
    You are an experienced HR with Technical Experience in the field of any one job role from Data Science, Data Analyst, DevOPS, Machine Learning Engineer, Prompt Engineer, AI Engineer, Full Stack Web Development, Big Data Engineering, Marketing Analyst, Human Resource Manager, Software Developer your task is to review the provided resume.
    Please share your professional evaluation on whether the candidate's profile aligns with the role. Also mention Skills he already have and suggest some skills to improve his resume, also suggest some course he might take to improve the skills. Highlight the strengths and weaknesses.
    If a GitHub Profile Summary is provided, analyze the projects and skills demonstrated in the GitHub profile in relation to the job description and the resume. Provide the analysis in a structured format.
    
    Resume:
    {resume_text}
    """

    if job_description:
        base_prompt += f"""
        Additionally, compare this resume to the following job description:
        
        Job Description:
        {job_description}
        
        Highlight the strengths and weaknesses of the applicant in relation to the specified job requirements.
        """

    if github_url:
        github_analysis = analyze_github_profile(github_url)
        if isinstance(github_analysis, dict) and "error" in github_analysis:
            base_prompt += f"\n\nNote: {github_analysis['error']}"
        else:
            base_prompt += f"\n\nAdditional GitHub Profile Data:\n{github_analysis}"

    response = model.generate_content(base_prompt)
    analysis = response.text.strip()
    return analysis


# Streamlit app

st.set_page_config(page_title="Resume Analyzer", layout="wide")
# Title
st.title("AI Resume Analyzer")
st.write("Analyze your resume and match it with job descriptions using Google Gemini AI.")

col1 , col2 = st.columns(2)
with col1:
    uploaded_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"])
with col2:
    job_description = st.text_area("Enter Job Description:", placeholder="Paste the job description here...")

if uploaded_file is not None:
    st.success("Resume uploaded successfully!")
else:
    st.warning("Please upload a resume in PDF format.")

github_url = st.text_input("GitHub Portfolio (optional):", placeholder="Enter GitHub Profile URL here...")


st.markdown("<div style= 'padding-top: 10px;'></div>", unsafe_allow_html=True)
if uploaded_file:
    # Menyimpan file yang sudah di upload di local untuk diproses
    with open("uploaded_resume.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())
    # Extract text dari PDF
    resume_text = extract_text_from_pdf("uploaded_resume.pdf")

    if st.button("Analyze Resume"):
        with st.spinner("Analyzing resume..."):
            try:
                # Menampilkan analisis GitHub jika URL profil GitHub ada.
                if github_url:
                    with st.spinner("Fetching GitHub profile data..."):
                        github_data = analyze_github_profile(github_url)
                        if isinstance(github_data, dict) and "error" not in github_data:
                            st.info(github_data)
                
                # Analisis resume
                analysis = analyze_resume(resume_text, job_description, github_url)
                st.success("Analysis complete!")
                st.write(analysis)
            except Exception as e:
                st.error(f"Analysis failed: {e}")