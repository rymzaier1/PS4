
import sys
import tempfile
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
import torchvision.transforms as transforms

# =====================================
# CONFIGURATION
# =====================================

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

CNN_MODEL_PATH = ROOT_DIR / "models" / "best_cnn.pth"

# =====================================
# IMPORT DU VRAI MODELE CNN
# =====================================

from src.models.cnn_model import CNNModel


# =====================================
# CHARGEMENT DU MODELE CNN
# =====================================

@st.cache_resource
def load_cnn_model():

    if not CNN_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle CNN introuvable : {CNN_MODEL_PATH}"
        )

    checkpoint = torch.load(
        CNN_MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    # Récupération des classes depuis le checkpoint
    classes = checkpoint["classes"]
    num_classes = checkpoint["num_classes"]

    # Création de la même architecture que pendant l'entraînement
    model = CNNModel(num_classes=num_classes)

    # Chargement des poids entraînés
    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    return model, classes


# =====================================
# PRETRAITEMENT ET PREDICTION IMAGE
# =====================================

def predict_image(image, model, classes):

    # Conserver le format RGB utilisé pendant l'entraînement
    image = image.convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5]
        )
    ])

    image_tensor = transform(image).unsqueeze(0)

    model.eval()

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(
            probabilities, dim=1
        )

    predicted_index = predicted.item()

    prediction = classes[predicted_index]

    confidence_score = confidence.item()

    return prediction, confidence_score


# =====================================
# STREAMLIT PAGE
# =====================================

st.set_page_config(
    page_title="Sign Language Recognition",
    page_icon="🤟",
    layout="wide"
)

st.title("🤟 Sign Language Recognition")

st.markdown("""
Application de reconnaissance de la langue des signes
combinant le Deep Learning et le suivi des mains.
""")

st.divider()


# =====================================
# NAVIGATION
# =====================================

tab1, tab2 = st.tabs([
    "🖼️ Reconnaissance d'images (CNN)",
    "🎥 Reconnaissance vidéo (MediaPipe + LSTM)"
])


# =====================================
# TAB 1 : CNN IMAGE RECOGNITION
# =====================================

with tab1:

    st.header("Reconnaissance d'une image")

    st.write(
        "Charge une image contenant un signe de l'alphabet "
        "pour identifier la lettre correspondante."
    )

    uploaded_image = st.file_uploader(
        "Choisir une image",
        type=["jpg", "jpeg", "png"],
        key="image_uploader"
    )

    if uploaded_image is not None:

        try:

            image = Image.open(uploaded_image).convert("RGB")

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    image,
                    caption="Image chargée",
                    use_container_width=True
                )

            with col2:

                model, classes = load_cnn_model()

                prediction, confidence = predict_image(
                    image,
                    model,
                    classes
                )

                st.success(
                    f"Lettre reconnue : {prediction}"
                )

                st.metric(
                    "Confiance",
                    f"{confidence * 100:.2f}%"
                )

                if prediction == "space":
                    st.info("Le signe reconnu correspond à un espace.")

                elif prediction == "nothing":
                    st.info("Aucun signe de lettre détecté.")

                elif prediction == "del":
                    st.info("Le signe reconnu correspond à la suppression.")

        except Exception as e:

            st.error(f"Erreur de reconnaissance : {e}")


# =====================================
# TAB 2 : LSTM VIDEO RECOGNITION
# =====================================

with tab2:

    st.header("Reconnaissance des signes dans une vidéo")

    st.write("""
    Charge une vidéo contenant les signes A, B, C, D ou E.
    Le système détecte et suit les landmarks de la main,
    puis utilise le modèle LSTM pour reconnaître les signes.
    """)

    uploaded_video = st.file_uploader(
        "Choisir une vidéo",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_uploader"
    )

    if uploaded_video is not None:

        st.video(uploaded_video)

        if st.button(
            "🚀 Analyser la vidéo",
            type="primary",
            key="analyze_video"
        ):

            progress_bar = st.progress(0)
            status_text = st.empty()

            try:

                from src.tracking.video_processor import VideoProcessor

                with tempfile.TemporaryDirectory() as temp_dir:

                    input_path = Path(temp_dir) / "input_video.mp4"
                    output_path = Path(temp_dir) / "annotated_video.mp4"

                    with open(input_path, "wb") as file:
                        file.write(uploaded_video.getvalue())

                    status_text.info(
                        "Initialisation du modèle MediaPipe et LSTM..."
                    )

                    processor = VideoProcessor()

                    def update_progress(value):

                        progress_bar.progress(
                            min(int(value * 100), 100)
                        )

                        status_text.info(
                            f"Traitement de la vidéo : {value * 100:.1f}%"
                        )

                    results = processor.process_video(
                        input_path,
                        output_path,
                        progress_callback=update_progress
                    )

                    progress_bar.progress(100)

                    status_text.success(
                        "Analyse vidéo terminée !"
                    )

                    video_bytes = output_path.read_bytes()

                    st.subheader("Vidéo avec annotations")

                    st.video(video_bytes)

                    st.download_button(
                        label="📥 Télécharger la vidéo annotée",
                        data=video_bytes,
                        file_name="sign_language_annotated.mp4",
                        mime="video/mp4"
                    )

                    st.divider()

                    st.subheader("Résultats de reconnaissance")

                    col1, col2 = st.columns(2)

                    with col1:

                        st.metric(
                            "Nombre total de frames",
                            results["total_frames"]
                        )

                    with col2:

                        st.metric(
                            "Signes reconnus",
                            len(results["recognized_signs"])
                        )

                    predictions = results["predictions"]

                    if predictions:

                        st.subheader("Fréquence des signes reconnus")

                        st.bar_chart(predictions)

                        st.subheader("Signes détectés")

                        recognized_text = " → ".join(
                            results["recognized_signs"]
                        )

                        st.info(recognized_text)

                    else:

                        st.warning(
                            "Aucun signe reconnu. "
                            "Vérifie que la main est visible "
                            "et suffisamment éclairée."
                        )

            except Exception as e:

                st.error(
                    f"Erreur pendant le traitement vidéo : {e}"
                )

                st.exception(e)


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "Sign Language Recognition | "
    "CNN · MediaPipe Hand Tracking · LSTM · PyTorch · Streamlit"
)
