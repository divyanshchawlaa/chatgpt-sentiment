
from pathlib import Path

import streamlit as st
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "distilbert_sentiment_augmented"


# Page configuration
st.set_page_config(
    page_title="ChatGPT Education Sentiment Analyzer",
    page_icon="💬",
    layout="centered"
)


# Load DistilBERT model and tokenizer
@st.cache_resource
def load_model():

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Model directory not found: {MODEL_DIR}"
        )

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR)
    )

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


# Application title
st.title("💬 ChatGPT Education Sentiment Analyzer")

st.write(
    "Enter a public post or statement about ChatGPT in education. "
    "The fine-tuned DistilBERT model will classify its sentiment "
    "as positive, negative, or neutral."
)

st.divider()


# Load model
try:
    tokenizer, model, device = load_model()

except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()


# Sentiment labels
id2label = {
    0: "negative",
    1: "neutral",
    2: "positive"
}


# Prediction function
def predict_sentiment(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0].cpu().numpy()

    predicted_class = int(probabilities.argmax())

    return (
        id2label[predicted_class],
        probabilities
    )


# User input
user_text = st.text_area(
    "Enter text for sentiment analysis:",
    height=160,
    placeholder=(
        "Example: ChatGPT is an amazing tool that makes "
        "learning programming much easier..."
    )
)


# Analyse button
if st.button(
    "Analyse Sentiment",
    type="primary",
    use_container_width=True
):

    if not user_text.strip():

        st.warning("Please enter some text before analysing.")

    else:

        prediction, probabilities = predict_sentiment(
            user_text.strip()
        )

        st.subheader("Analysis Result")

        if prediction == "positive":
            st.success("Predicted sentiment: Positive 😊")

        elif prediction == "negative":
            st.error("Predicted sentiment: Negative 😟")

        else:
            st.info("Predicted sentiment: Neutral 😐")

        # Display scores
        st.write("**Model-estimated scores**")

        score_df = pd.DataFrame({
            "Sentiment": [
                "Negative",
                "Neutral",
                "Positive"
            ],
            "Score": probabilities
        }).set_index("Sentiment")

        st.bar_chart(score_df)

        # Display percentages
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Negative",
                f"{probabilities[0] * 100:.1f}%"
            )

        with col2:
            st.metric(
                "Neutral",
                f"{probabilities[1] * 100:.1f}%"
            )

        with col3:
            st.metric(
                "Positive",
                f"{probabilities[2] * 100:.1f}%"
            )


# Model information
st.divider()

st.subheader("About the Model")

col1, col2 = st.columns(2)

with col1:
    st.metric("Validation Accuracy", "81.85%")

with col2:
    st.metric("Validation Macro F1", "79.86%")

st.caption(
    "The application uses a fine-tuned DistilBERT transformer "
    "model trained on an education-related ChatGPT sentiment dataset. "
    "The reported figures are validation metrics."
)

st.caption(
    "The model estimates sentiment from text. Its predictions "
    "may be incorrect, particularly for ambiguous statements, "
    "sarcasm, or context-dependent opinions."
)

st.caption(
    f"Model device: {device}"
)
