"""
TruthLens Configuration File
Contains all configurable parameters for the project
"""

import os

# Project Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = BASE_DIR
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# Create directories if they don't exist
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Dataset Configuration
DATASET_FILE = os.path.join(DATA_DIR, "pakistani_dataset_consolidated.csv")

# Legacy paths (kept for backwards compatibility)
FAKE_NEWS_FILE = DATASET_FILE
REAL_NEWS_FILE = DATASET_FILE

# Text Processing Configuration
MAX_TEXT_LENGTH = 512  # Maximum tokens for transformer models
MIN_TEXT_LENGTH = 10   # Minimum words required for analysis

# Model Configuration
MODEL_CONFIG = {
    "transformer_model": "distilbert-base-uncased",  # Lighter model for faster training
    "sentiment_model": "distilbert-base-uncased-finetuned-sst-2-english",
    "emotion_model": "j-hartmann/emotion-english-distilroberta-base",
    "batch_size": 16,
    "learning_rate": 2e-5,
    "epochs": 3,
    "test_size": 0.2,
    "random_state": 42,
}

# Textual Rating Categories (from Pakistani dataset)
# Maps various ratings to risk levels
RATING_CATEGORIES = {
    # High risk (Fake/False)
    "false": 1.0,
    "pants on fire": 1.0,
    "fake": 1.0,
    "pants on fire!": 1.0,
    
    # Medium-High risk (Mostly False/Misleading)
    "misleading": 0.8,
    "mostly false": 0.8,
    "barely true": 0.7,
    
    # Medium risk (Half True/Mixed)
    "half true": 0.5,
    "half-true": 0.5,
    "mixture": 0.5,
    "partially true": 0.5,
    "partially false": 0.5,
    
    # Low-Medium risk (Mostly True)
    "mostly true": 0.3,
    
    # Low risk (True)
    "true": 0.0,
    "correct": 0.0,
    
    # Special categories
    "satire": 0.6,  # Satire can be misleading if taken seriously
    "unverified": 0.5,
    "unproven": 0.5,
}

# Binary classification mapping
BINARY_LABEL_MAPPING = {
    # Fake (1)
    "false": 1,
    "pants on fire": 1,
    "pants on fire!": 1,
    "fake": 1,
    "misleading": 1,
    "mostly false": 1,
    "barely true": 1,
    "satire": 1,
    
    # Real (0)
    "true": 0,
    "correct": 0,
    "mostly true": 0,
    "half true": 0,
    "half-true": 0,
}

# Emotion Categories (based on Ekman's basic emotions)
EMOTION_CATEGORIES = [
    "anger",
    "disgust", 
    "fear",
    "joy",
    "sadness",
    "surprise",
    "neutral"
]

# Risk Score Weights
RISK_WEIGHTS = {
    "fake_news_probability": 0.5,      # Weight for fake news detection
    "negative_sentiment": 0.2,          # Weight for negative sentiment
    "high_emotion_intensity": 0.3,      # Weight for emotional manipulation
}

# Emotion Risk Multipliers (emotionally manipulative content)
EMOTION_RISK_MULTIPLIERS = {
    "anger": 1.5,
    "fear": 1.5,
    "disgust": 1.3,
    "sadness": 1.2,
    "surprise": 1.0,
    "joy": 0.8,
    "neutral": 0.5,
}

# Risk Levels
RISK_LEVELS = {
    "LOW": (0.0, 0.3),
    "MEDIUM": (0.3, 0.6),
    "HIGH": (0.6, 0.8),
    "CRITICAL": (0.8, 1.0),
}

# Streamlit Dashboard Configuration
DASHBOARD_CONFIG = {
    "page_title": "TruthLens - Fake News Detection",
    "page_icon": "🔍",
    "layout": "wide",
}
