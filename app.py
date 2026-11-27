
from pathlib import Path
from huggingface_hub import hf_hub_download

import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from ultralytics import YOLO

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="NEUROSCAN AI",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
@st.cache_resource
def download_model(filename):
    return hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=filename
    )
MODEL_DIR = BASE_DIR / "models"
IMAGE_SIZE = (224, 224)

MODEL_FILES = {
    "CNN from Scratch": "CNN_Scratch.weights.h5",
    "VGG16": "VGG16.weights.h5",
    "ResNet50": "ResNet50.weights.h5",
    "YOLOv11": "best.pt"
}

HF_REPO_ID = "sudhikshaphalke/neuroscan-ai-models"

MODEL_DESCRIPTIONS = {
    "CNN from Scratch": "Custom convolutional neural network",
    "VGG16": "Transfer learning with VGG16",
    "ResNet50": "Deep residual network",
    "YOLOv11": "YOLO image classification"
}

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071426, #0b2033);
    color: #f2f7fa;
}
.block-container {
    padding-top: 2rem;
    max-width: 1250px;
}
.hero {
    padding: 38px;
    border: 1px solid #1b5261;
    border-radius: 22px;
    background: linear-gradient(115deg, #102d42, #123e4b);
    margin-bottom: 28px;
}
.hero h1 {
    font-size: 48px;
    color: #ffffff;
    margin-bottom: 5px;
}
.hero p {
    color: #a9cbd3;
    font-size: 17px;
}
.tag {
    color: #55e0ce;
    letter-spacing: 3px;
    font-size: 12px;
    font-weight: bold;
}

.metric {
    background: #10283b;
    border: 1px solid #1d4859;
    padding: 22px;
    border-radius: 16px;
    height: 150px;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}

.metric h3 {
    color: #9bbbc5;
    font-size: 13px;
    line-height: 1.4;
    margin: 0;
    min-height: 36px;
}

.metric h2 {
    color: #54ddcb;
    font-size: 25px;
    margin: 0;
}

.section {
    color: #55ddcb;
    font-size: 23px;
    font-weight: 700;
    margin-top: 22px;
}
.stButton button {
    background: #26b9a8;
    color: #061a25;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}
.stButton button:hover {
    background: #5ce1d0;
    color: #061a25;
}

/* PREMIUM SIDEBAR DESIGN */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #091827 0%,
        #102d40 100%
    );
    border-right: 1px solid #1b5261;
}

[data-testid="stSidebar"] h2 {
    color: #55ddcb;
    font-size: 25px;
    font-weight: 800;
}

[data-testid="stSidebar"] p {
    color: #a9cbd3;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 12px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: #142f43;
    border: 1px solid #245064;
    border-radius: 12px;
    padding: 12px;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #1b4859;
    border-color: #55ddcb;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# CNN FROM SCRATCH ARCHITECTURE
# --------------------------------------------------

def build_cnn_scratch():

    layers = tf.keras.layers

    inp = layers.Input(shape=(224, 224, 3))

    x = layers.Rescaling(-1 / 255, offset=1.0)(inp)

    for filters in [32, 64, 128, 256]:
        x = layers.Conv2D(
            filters, 3,
            padding="same",
            use_bias=False
        )(x)

        x = layers.GroupNormalization(groups=8)(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)

    x = layers.Concatenate()([
        layers.GlobalAveragePooling2D()(x),
        layers.GlobalMaxPooling2D()(x)
    ])

    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Dense(
        64,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4)
    )(x)

    x = layers.Dropout(0.3)(x)

    out = layers.Dense(1, activation="sigmoid")(x)

    return tf.keras.Model(inp, out, name="CNN_Scratch")


# --------------------------------------------------
# TRANSFER LEARNING ARCHITECTURES
# --------------------------------------------------

def build_transfer_model(model_name):

    layers = tf.keras.layers

    if model_name == "VGG16":

        base = tf.keras.applications.VGG16(
            weights=None,
            include_top=False,
            input_shape=(224, 224, 3)
        )

        preprocess = tf.keras.applications.vgg16.preprocess_input

    elif model_name == "ResNet50":

        base = tf.keras.applications.ResNet50(
            weights=None,
            include_top=False,
            input_shape=(224, 224, 3)
        )

        preprocess = tf.keras.applications.resnet50.preprocess_input

    else:
        raise ValueError("Unknown transfer learning model")

    base.trainable = True

    # Match the original training architecture
    for layer in base.layers[:-20]:
        layer.trainable = False

    for layer in base.layers[-20:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    inp = layers.Input(shape=(224, 224, 3))

    x = layers.Lambda(preprocess)(inp)
    x = base(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)

    out = layers.Dense(1, activation="sigmoid")(x)

    return tf.keras.Model(inp, out, name=model_name)


# --------------------------------------------------
# LOAD SAVED KERAS MODELS
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading trained model...")
def load_keras_model(model_name, model_path):

    if model_name == "CNN from Scratch":
        model = build_cnn_scratch()

    elif model_name in ["VGG16", "ResNet50"]:
        model = build_transfer_model(model_name)

    else:
        raise ValueError("Unsupported Keras model")

    model.load_weights(model_path)

    return model


# --------------------------------------------------
# LOAD YOLO MODEL
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading YOLOv11...")
def load_yolo_model(model_path):

    return YOLO(model_path)


# --------------------------------------------------
# PREDICTION FUNCTIONS
# --------------------------------------------------

def predict_keras(model_name, image, model_path):

    model = load_keras_model(model_name, model_path)

    resized = image.resize(IMAGE_SIZE)

    image_array = np.asarray(
        resized,
        dtype=np.float32
    )

    image_array = np.expand_dims(image_array, axis=0)

    prediction = float(
        np.squeeze(model.predict(image_array, verbose=0))
    )

    if prediction >= 0.5:
        label = "Parkinson"
        confidence = prediction
    else:
        label = "Healthy"
        confidence = 1.0 - prediction

    return label, confidence


def predict_yolo(image, model_path):

    model = load_yolo_model(model_path)

    results = model.predict(
        source=image,
        imgsz=224,
        verbose=False
    )

    result = results[0]

    if result.probs is None:
        raise ValueError("YOLO did not return classification probabilities.")

    class_id = int(result.probs.top1)
    confidence = float(result.probs.top1conf)

    label = str(result.names[class_id])

    return label, confidence


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:
    st.markdown("## 🧠 NEUROSCAN AI")
    st.caption("AI-powered research platform")

    st.markdown("---")
    st.markdown("### NAVIGATION")

    selected_page = st.radio(
        "Go to",
        [
            "🏠 Dashboard",
            "🔬 Image Analysis",
            "📊 Model Comparison",
            "📁 Research Overview",
            "ℹ️ About Project"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.caption("Four models • One research platform")
    st.caption("Educational research prototype")


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

if selected_page == "🏠 Dashboard":

    hero_left, hero_right = st.columns([1.3, 1])

    with hero_left:
        st.markdown("""
        <div class="hero">
            <div class="tag">AI • NEUROSCIENCE • RESEARCH</div>
            <h1>🧠 NEUROSCAN AI</h1>
            <p>Exploring intelligent image classification
            for Parkinson's disease research.</p>
            <p>Four machine learning approaches.
            One research dashboard.</p>
        </div>
        """, unsafe_allow_html=True)

    with hero_right:
        brain_image = BASE_DIR / "assets" / "brain_hero.png"
        if brain_image.exists():
            st.image(str(brain_image), width="stretch")
        else:
            st.markdown(
                "<div style='font-size:150px; text-align:center;'>🧠</div>",
                unsafe_allow_html=True
            )

# --------------------------------------------------
# RESEARCH OVERVIEW
# --------------------------------------------------
if selected_page == "📁 Research Overview":
    st.markdown(
        '<div class="section">Research Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    for col, heading, value in [
        (c1, "AI MODELS", "04"),
        (c2, "BEST RECORDED TEST ACCURACY", "95%"),
        (c3, "CLASSIFICATION", "02 Classes"),
        (c4, "PROJECT TYPE", "Research")
    ]:
        with col:
            st.markdown(
                f'<div class="metric"><h3>{heading}</h3>'
                f'<h2>{value}</h2></div>',
                unsafe_allow_html=True
            )

# --------------------------------------------------
# MODEL CARDS
# --------------------------------------------------

if selected_page == "🏠 Dashboard":
    st.markdown(
        '<div class="section">Explore the Models</div>',
        unsafe_allow_html=True
    )

    cols = st.columns(4)

    for col, (name, description) in zip(
        cols, MODEL_DESCRIPTIONS.items()
    ):
        with col:
            with st.container(border=True):
                st.markdown(f"### {name}")
                st.caption(description)

# --------------------------------------------------
# IMAGE ANALYSIS
# --------------------------------------------------


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

if selected_page == "📊 Model Comparison":

    st.markdown(
        '<div class="section">Model Performance Comparison</div>',
        unsafe_allow_html=True
    )

    comparison_data = [
        {
            "Model": "CNN from Scratch",
            "Accuracy": "35%",
            "Precision": "35%",
            "Recall": "100%",
            "Specificity": "0%",
            "ROC-AUC": "0.519",
            "PR-AUC": "0.571",
            "Inference (ms)": "34.06"
        },
        {
            "Model": "VGG16",
            "Accuracy": "85%",
            "Precision": "75%",
            "Recall": "85.71%",
            "Specificity": "84.62%",
            "ROC-AUC": "0.800",
            "PR-AUC": "0.956",
            "Inference (ms)": "794.88"
        },
        {
            "Model": "ResNet50",
            "Accuracy": "85%",
            "Precision": "75%",
            "Recall": "85.71%",
            "Specificity": "84.62%",
            "ROC-AUC": "0.800",
            "PR-AUC": "0.978",
            "Inference (ms)": "364.40"
        },
        {
            "Model": "YOLOv11",
            "Accuracy": "95%",
            "Precision": "100%",
            "Recall": "85.71%",
            "Specificity": "100%",
            "ROC-AUC": "0.967",
            "PR-AUC": "0.957",
            "Inference (ms)": "17.35"
        }
    ]

    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True
    )

    import pandas as pd

    csv_report = pd.DataFrame(comparison_data).to_csv(index=False)

    st.download_button(
        label="📥 Download Model Comparison Report",
        data=csv_report,
        file_name="NEUROSCAN_AI_Model_Comparison.csv",
        mime="text/csv",
        use_container_width=True
    )


    st.markdown("### Model Accuracy Comparison")

    accuracy_chart = {
        "Model": [
            "CNN from Scratch",
            "VGG16",
            "ResNet50",
            "YOLOv11"
        ],
        "Accuracy": [0.35, 0.85, 0.85, 0.95]
    }

    st.bar_chart(
        accuracy_chart,
        x="Model",
        y="Accuracy",
        y_label="Test Accuracy",
        color="#26b9a8"
    )

    st.markdown("### Model Precision Comparison")

    precision_chart = {
        "Model": [
            "CNN from Scratch",
            "VGG16",
            "ResNet50",
            "YOLOv11"
        ],
        "Precision": [0.35, 0.75, 0.75, 1.00]
    }

    st.bar_chart(
        precision_chart,
        x="Model",
        y="Precision",
        y_label="Precision Score",
        color="#8b9cf6"
    )

    st.markdown("### Model Recall Comparison")

    recall_chart = {
        "Model": [
            "CNN from Scratch",
            "VGG16",
            "ResNet50",
            "YOLOv11"
        ],
        "Recall": [1.00, 0.8571, 0.8571, 0.8571]
    }

    st.bar_chart(
        recall_chart,
        x="Model",
        y="Recall",
        y_label="Recall Score",
        color="#b49af5"
    )

    st.markdown("### Model ROC-AUC Comparison")

    roc_chart = {
        "Model": [
            "CNN from Scratch",
            "VGG16",
            "ResNet50",
            "YOLOv11"
        ],
        "ROC-AUC": [0.5185, 0.800, 0.800, 0.967]
    }

    st.bar_chart(
        roc_chart,
        x="Model",
        y="ROC-AUC",
        y_label="ROC-AUC Score",
        color="#e0a4d5"
    )

    st.markdown("### Model PR-AUC Comparison")

    pr_chart = {
        "Model": [
            "CNN from Scratch",
            "VGG16",
            "ResNet50",
            "YOLOv11"
        ],
        "PR-AUC": [0.5714, 0.9560, 0.9780, 0.9571]
    }

    st.bar_chart(
        pr_chart,
        x="Model",
        y="PR-AUC",
        y_label="PR-AUC Score",
        color="#e8b66d"
    )
    
    st.markdown("### Model Inference Speed Comparison")

    speed_chart = {
        "Model": [
            "CNN from Scratch",
            "VGG16",
            "ResNet50",
            "YOLOv11"
        ],
        "Inference Time (ms)": [34.06, 794.88, 364.40, 17.35]
    }

    st.bar_chart(
        speed_chart,
        x="Model",
        y="Inference Time (ms)",
        y_label="Milliseconds per Image",
        color="#55ddcb"
    )

    
    st.markdown("### Model Specificity Comparison")

    specificity_chart = {
        "Model": [
            "CNN from Scratch",
            "VGG16",
            "ResNet50",
            "YOLOv11"
        ],
        "Specificity": [0.0, 0.8462, 0.8462, 1.0]
    }

    st.bar_chart(
        specificity_chart,
        x="Model",
        y="Specificity",
        y_label="Specificity Score",
        color="#7bc8e8"
    )

    st.markdown("### Performance Highlights")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Best Test Accuracy", "YOLOv11", "95%")

    with col2:
        st.metric("Best Precision", "YOLOv11", "100%")

    with col3:
        st.metric("Fastest Inference", "YOLOv11", "17.35 ms")

    st.info(
        "Evaluation was performed on a small test set of 20 images. "
        "These results are experimental and should not be interpreted "
        "as evidence of clinical diagnostic performance."
    )

# --------------------------------------------------
# IMAGE ANALYSIS
# --------------------------------------------------

if selected_page == "🔬 Image Analysis":

    st.markdown(
        '<div class="section">Image Analysis</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1, 1])

    with left:

        st.write("#### Upload a research image")

        uploaded = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"]
        )

        selected_model = st.selectbox(
            "Select a trained model",
            list(MODEL_FILES.keys())
        )

        if uploaded is not None:

            try:
                image = Image.open(uploaded).convert("RGB")

                st.image(
                    image,
                    caption="Uploaded research image",
                    width="stretch"
                )

            except Exception as error:
                st.error(f"Could not open image: {error}")
                image = None

        else:
            image = None

    with right:

        st.write("#### Analysis workspace")

        st.write("**Selected model:**", selected_model)

        if image is None:

            st.info(
                "Upload an image to begin the analysis."
            )

        else:

            st.success("Image uploaded successfully.")

            if st.button(
                "Analyze Image",
                use_container_width=True
            ):

                model_path = Path(download_model(MODEL_FILES[selected_model]))

                try:

                    with st.spinner(
                        f"Analyzing image using {selected_model}..."
                    ):

                        if selected_model == "YOLOv11":

                            label, confidence = predict_yolo(
                                image,
                                str(model_path)
                            )

                        else:

                            label, confidence = predict_keras(
                                selected_model,
                                image,
                                str(model_path)
                            )

                    st.markdown("---")

                    st.write("### Prediction Result")

                    if label.lower() == "parkinson":
                        st.error("Model prediction: Parkinson")

                    elif label.lower() == "healthy":
                        st.success("Model prediction: Healthy")

                    else:
                        st.info(f"Model prediction: {label}")

                    st.metric(
                        "Prediction Confidence",
                        f"{confidence * 100:.2f}%"
                    )

                    st.progress(
                        max(0.0, min(1.0, confidence))
                    )

                    st.caption(
                        "Confidence is the model's output score, "
                        "not a measure of diagnostic certainty."
                    )

                except Exception as error:

                    st.error(
                        f"Prediction could not be completed: {error}"
                    )

                    st.info(
                        "Please share the complete error message "
                        "so the model connection can be corrected."
                    )


# --------------------------------------------------
# ABOUT AND DISCLAIMER
# --------------------------------------------------

# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

if selected_page == "ℹ️ About Project":

    st.markdown(
        '<div class="section">About NEUROSCAN AI</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    ### An AI-powered Parkinson's disease research prototype

    NEUROSCAN AI is a student research project exploring
    image classification using four deep learning approaches.

    ### Models used

    - **CNN from Scratch:** A custom convolutional neural network.
    - **VGG16:** A deep learning model using transfer learning.
    - **ResNet50:** A residual neural network.
    - **YOLOv11:** An image classification model from the YOLO family.

    ### Project objectives

    - Explore different deep learning architectures.
    - Classify uploaded images into Healthy and Parkinson classes.
    - Compare model performance using evaluation metrics.
    - Present predictions through an interactive research dashboard.

    ### Technology stack

    - Python
    - TensorFlow / Keras
    - Ultralytics YOLO
    - Streamlit
    - NumPy and Pillow
    """)

    st.markdown("### Important research disclaimer")

    st.warning(
        "NEUROSCAN AI is an educational research prototype only. "
        "It is not clinically validated and must not be used "
        "for diagnosis, treatment, or healthcare decisions."
    )

    st.caption("Developed as an academic machine learning project.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

if selected_page != "ℹ️ About Project":
    st.markdown("---")
    st.caption("NEUROSCAN AI • Research Prototype • 2026")
