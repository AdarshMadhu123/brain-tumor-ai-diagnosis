import streamlit as st
import requests
import base64
from PIL import Image
import io

st.set_page_config(page_title="Brain Tumor AI Diagnosis", layout="centered")

st.title("🧠 Advanced AI Medical Intelligence Platform")
st.markdown("Upload a brain MRI scan to get an AI-assisted diagnosis, explainability heatmap, and preliminary report.")

API_URL = "http://127.0.0.1:5000/predict"
HISTORY_URL = "http://127.0.0.1:5000/history"

tab1, tab2 = st.tabs(["Diagnose", "Prediction History"])

with tab1:
    uploaded_file = st.file_uploader("Upload MRI scan", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded MRI Scan", width=300)

        if st.button("Analyze"):
            with st.spinner("Analyzing scan..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                response = requests.post(API_URL, files=files)

            if response.status_code == 200:
                result = response.json()

                st.success("Analysis complete")

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Predicted Class", result["predicted_class"].capitalize())
                with col2:
                    st.metric("Confidence", str(result["confidence"]) + "%")

                st.subheader("Probability Breakdown")
                st.bar_chart(result["all_probabilities"])

                st.subheader("Grad-CAM Explainability")
                gradcam_bytes = base64.b64decode(result["gradcam_image_base64"])
                gradcam_image = Image.open(io.BytesIO(gradcam_bytes))
                st.image(gradcam_image, caption="Model attention heatmap", width=400)

                st.subheader("AI-Generated Preliminary Report")
                st.info(result["report"])

                st.caption("⚠️ This is an AI-assisted decision-support tool, not a medical diagnosis. Consult a qualified radiologist.")
            else:
                st.error("Prediction failed: " + response.text)

with tab2:
    st.subheader("Past Predictions")
    if st.button("Refresh History"):
        history_response = requests.get(HISTORY_URL)
        if history_response.status_code == 200:
            history_data = history_response.json()
            if len(history_data) == 0:
                st.write("No predictions yet.")
            else:
                for record in history_data:
                    with st.expander(record["filename"] + " — " + record["prediction"] + " (" + str(record["confidence"]) + "%)"):
                        st.write("Timestamp:", record["timestamp"])
                        st.write("Report:", record["report"])
        else:
            st.error("Could not fetch history")