"""
AI-Driven Patrolling & Bandobast Automation System
Single-file reference implementation for screening task
"""

# ------------------ IMPORTS ------------------
from fastapi import FastAPI, UploadFile, File
from typing import List
import cv2
import numpy as np
import uuid
import datetime

# ML / CV
from ultralytics import YOLO

# Vector DB (RAG)
import faiss
from sentence_transformers import SentenceTransformer

# LLM (open-source friendly)
from transformers import pipeline

# ------------------ APP INIT ------------------
app = FastAPI(title="CopMap AI System")

# ------------------ LOAD MODELS ------------------
# YOLO object detection
yolo = YOLO("yolov8n.pt")  # lightweight, free

# Embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# LLM for summaries (small, free)
llm = pipeline(
    "text-generation",
    model="google/flan-t5-base",
    max_length=256
)

# ------------------ VECTOR DB ------------------
DIM = 384
index = faiss.IndexFlatL2(DIM)
rag_documents = []  # stores text history

# ------------------ UTILS ------------------
def get_embedding(text: str):
    return embedder.encode([text])[0]

def store_rag(text: str):
    emb = get_embedding(text)
    index.add(np.array([emb]).astype("float32"))
    rag_documents.append(text)

def retrieve_rag(query: str, k=3):
    if index.ntotal == 0:
        return []
    q_emb = get_embedding(query)
    _, idx = index.search(np.array([q_emb]).astype("float32"), k)
    return [rag_documents[i] for i in idx[0]]

# ------------------ CV LOGIC ------------------
def analyze_image(image: np.ndarray):
    result = yolo(image)[0]

    people = 0
    vehicles = 0
    weapons = 0

    for box in result.boxes:
        cls = int(box.cls[0])
        label = yolo.names[cls]

        if label == "person":
            people += 1
        elif label in ["car", "bus", "truck", "motorbike"]:
            vehicles += 1
        elif label in ["knife", "baseball bat"]:
            weapons += 1

    return {
        "people_count": people,
        "vehicles": vehicles,
        "weapons_detected": weapons
    }

# ------------------ RISK ENGINE ------------------
def calculate_risk(data):
    risk = 0.0
    if data["people_count"] > 40:
        risk += 0.4
    if data["weapons_detected"] > 0:
        risk += 0.4
    if data["vehicles"] > 10:
        risk += 0.2

    return min(risk, 1.0)

def generate_alert(risk):
    if risk > 0.7:
        return "HIGH"
    elif risk > 0.4:
        return "MEDIUM"
    return "LOW"

# ------------------ LLM SUMMARY ------------------
def generate_summary(context, retrieved_docs):
    prompt = f"""
You are a police intelligence assistant.

Current Situation:
{context}

Past Similar Incidents:
{retrieved_docs}

Give:
- Risk level
- Reason
- Recommendation
"""

    return llm(prompt)[0]["generated_text"]

# ------------------ API ------------------
@app.post("/analyze-image")
async def analyze_image_api(file: UploadFile = File(...)):
    image_bytes = await file.read()
    npimg = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    detection = analyze_image(image)
    risk_score = calculate_risk(detection)
    alert_level = generate_alert(risk_score)

    event_text = (
        f"People={detection['people_count']}, "
        f"Vehicles={detection['vehicles']}, "
        f"Weapons={detection['weapons_detected']}, "
        f"Risk={risk_score}"
    )

    # Store in RAG
    store_rag(event_text)

    # Retrieve context
    past_events = retrieve_rag(event_text)

    # LLM Summary
    summary = generate_summary(event_text, past_events)

    response = {
        "event_id": str(uuid.uuid4()),
        "timestamp": datetime.datetime.utcnow(),
        "detection": detection,
        "risk_score": risk_score,
        "alert_level": alert_level,
        "ai_summary": summary
    }

    return response

# ------------------ HEALTH CHECK ------------------
@app.get("/")
def root():
    return {"status": "CopMap AI System Running"}
