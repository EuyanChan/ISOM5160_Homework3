"""
ISOM5160 Homework 3 — Web-Attack Detection App (Fine-tuned Model)
"""

import streamlit as st
from transformers import pipeline

# =============================================================================
# BASIC CONFIGURATION
# =============================================================================
PATCH_NUMBER = "Patch v1"
STUDENT_ID = "21355460"

MODEL_HUB_ID = "imMaxine/WebAttackDetection" 
# =============================================================================

def print_patch():
    """Print the patch identifier to the console"""
    print(f"{PATCH_NUMBER} -- Streamlit web-attack detection app")

@st.cache_resource
def load_model(token=None):
    """Load the fine-tuned model"""
    classifier = pipeline(
        "text-classification",
        model=MODEL_HUB_ID,
        token=token,
        device="cpu",
        truncation=True,
        max_length=256,
        model_kwargs={"low_cpu_mem_usage": False},
    )
    return classifier

def classify_text(classifier, text):
    """
    Return (display_label, confidence_percentage) for one text input.
    """
    if not text or not text.strip():
        return "Empty Input", 0.0

    result = classifier(text)[0]
    
    # Get the original label and confidence
    raw_label = str(result["label"]).lower()
    score = result["score"]

    if "payload" in raw_label or "label_1" in raw_label or raw_label == "1":
        display_label = "Payload (Attack)"
    else:
        display_label = "Benign (Normal)"
        
    confidence = score * 100
    return display_label, confidence

def main():
    print_patch()
    
    st.title("ISOM5160")
    st.subheader("Homework 3 — Web-Attack Detection")
    
    st.write(f"**Student ID:** {STUDENT_ID}")
    st.warning("⚠️ **Note:** This application is a teaching prototype, not a production security control.")

    # Get token from Streamlit Cloud Secrets
    hf_token = None
    if "HF_TOKEN" in st.secrets:
        hf_token = st.secrets["HF_TOKEN"]

    # Load model
    try:
        with st.spinner("Loading fine-tuned model from Hugging Face..."):
            classifier = load_model(hf_token)
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return

    # Inputbox
    alert_text = st.text_area(
        "Paste an HTTP request, URL path, query string, or log entry:",
        value="GET /index.php?user=admin' OR '1'='1 HTTP/1.1",
        height=150,
    )

    if st.button("Classify"):
        label, confidence = classify_text(classifier, alert_text)
        
        if label == "Empty Input":
            st.error("Please enter some text before classifying.")
        else:
            st.write("### Result")
            st.success(f"**Prediction:** {label}")
            st.info(f"**Confidence:** {confidence:.2f}%")

if __name__ == "__main__":
    main()