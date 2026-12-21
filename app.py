import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("Resume Screening Chatbot")
st.write("match resume with job description")

job = st.text_area("Job Description place here")
resume = st.text_area("Resume Text place here")

if st.button("Check Match"):
    if job and resume:
        v = TfidfVectorizer()
        vec = v.fit_transform([job, resume])
        score = cosine_similarity(vec[0], vec[1])[0][0] * 100
        st.success(f"Match Score: {score:.2f}%")
        if score > 70:
            st.write("Super! this resume suits for job very well")
        else:
            st.write("add some more skills")
    else:
        st.warning("put both in box")
