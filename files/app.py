import streamlit as st
import cv2
import numpy as np
import os
from datetime import datetime
from ultralytics import YOLO
from deepface import DeepFace
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av

# ─── CONFIG ───────────────────────────────────────
st.set_page_config(page_title="Surveillance IA", layout="wide")
st.title("🎥 Surveillance en temps réel")

LIGNE_X_DEFAULT = 320

# ─── SIDEBAR ──────────────────────────────────────
st.sidebar.header("⚙️ Paramètres")
ligne_x = st.sidebar.slider("Position de la ligne", 100, 600, LIGNE_X_DEFAULT)
activer_emotion = st.sidebar.checkbox("Analyser les émotions", value=False)
seuil_confiance = st.sidebar.slider("Seuil de confiance", 0.1, 1.0, 0.5)

# Compteur partagé entre frames
if "nb_captures" not in st.session_state:
    st.session_state.nb_captures = 0

compteur_placeholder = st.sidebar.metric("📸 Captures", st.session_state.nb_captures)

# ─── MODÈLE ───────────────────────────────────────
@st.cache_resource
def charger_modele():
    model = YOLO("yolov8n.pt")
    model.overrides['imgsz'] = 320
    return model

model = charger_modele()

# ─── PROCESSEUR VIDÉO ─────────────────────────────
class VideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.ligne_x = LIGNE_X_DEFAULT
        self.activer_emotion = False
        self.seuil_confiance = 0.5
        self.positions_precedentes = {}
        self.compteur = 0
        self.dossier = "captures"
        os.makedirs(self.dossier, exist_ok=True)

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        h, w = img.shape[:2]
        self.compteur += 1

        # Ligne virtuelle
        cv2.line(img, (self.ligne_x, 0), (self.ligne_x, h), (0, 200, 255), 2)

        try:
            results = model(img, conf=self.seuil_confiance, verbose=False)
            objets_frame = {}

            for result in results:
                for i, box in enumerate(result.boxes):
                    cls = int(box.cls)
                    conf = box.conf.item()
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    label = f"{model.names[cls]} {conf:.2f}"

                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    cote = "gauche" if cx < self.ligne_x else "droite"
                    objet_id = f"{model.names[cls]}_{i}"
                    objets_frame[objet_id] = cote

                    # Détection traversée
                    if objet_id in self.positions_precedentes:
                        if self.positions_precedentes[objet_id] != cote:
                            self._capturer(img, x1, y1, x2, y2, label)
                            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 100), 4)

                    # Dessin
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    cv2.circle(img, (cx, cy), 4, (255, 255, 0), -1)

                    # Émotion (1 frame sur 15 pour ne pas surcharger)
                    if self.activer_emotion and model.names[cls] == "person":
                        if self.compteur % 15 == 0:
                            try:
                                analyse = DeepFace.analyze(
                                    img[y1:y2, x1:x2],
                                    actions=['emotion'],
                                    enforce_detection=False,
                                    silent=True
                                )
                                emotion = analyse[0]['dominant_emotion']
                                cv2.putText(img, f"{emotion}", (x1, y2 + 20),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                            except:
                                pass

            self.positions_precedentes = {k: v for k, v in objets_frame.items()}

        except Exception as e:
            cv2.putText(img, f"Erreur: {str(e)[:40]}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # Afficher compteur sur frame
        nb = len(os.listdir(self.dossier))
        cv2.putText(img, f"Captures: {nb}", (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def _capturer(self, frame, x1, y1, x2, y2, label):
        h, w = frame.shape[:2]
        crop = frame[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
        if crop.size == 0:
            return
        horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
        nom = label.split(" ")[0]
        chemin = os.path.join(self.dossier, f"{nom}_{horodatage}_{self.compteur:04d}.jpg")
        cv2.imwrite(chemin, crop)

# ─── INTERFACE ────────────────────────────────────
col1, col2 = st.columns([3, 1])

with col1:
    ctx = webrtc_streamer(
        key="surveillance",
        video_processor_factory=VideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    # Mettre à jour les paramètres en temps réel
    if ctx.video_processor:
        ctx.video_processor.ligne_x = ligne_x
        ctx.video_processor.activer_emotion = activer_emotion
        ctx.video_processor.seuil_confiance = seuil_confiance

with col2:
    st.subheader("📋 Infos")
    st.info(f"Ligne X : **{ligne_x}px**")
    st.info(f"Émotions : **{'ON' if activer_emotion else 'OFF'}**")
    st.warning("⚠️ Les captures sont sauvegardées **côté serveur**, pas sur ton PC.")
