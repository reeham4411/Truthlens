# 🔍 TruthLens

## AI-Based Fake News Detection with Sentiment & Emotion Analysis

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/ML-Scikit--Learn-orange.svg" alt="Scikit-Learn">
  <img src="https://img.shields.io/badge/NLP-NLTK%20%7C%20TextBlob-green.svg" alt="NLP">
  <img src="https://img.shields.io/badge/UI-Streamlit-red.svg" alt="Streamlit">
</p>

---

## 📋 Overview

**TruthLens** is an AI-powered system that combines **fake news detection** with **sentiment and emotion analysis** to identify and prioritize high-risk, emotionally manipulative content. Unlike traditional fact-checking systems that only determine true or false, TruthLens also evaluates the **psychological impact** of disinformation.

### Key Innovation

Traditional fake news detectors focus solely on factual accuracy. TruthLens goes further by:

1. **Detecting Misinformation**: Using ML models trained on labeled datasets
2. **Analyzing Emotional Manipulation**: Identifying content designed to provoke fear, anger, or anxiety
3. **Risk Scoring**: Combining both factors into a comprehensive risk assessment
4. **Actionable Recommendations**: Providing guidance based on the risk level

---

## 🏗️ System Architecture

```
┌─────────────────┐     ┌─────────────────────┐     ┌────────────────┐
│                 │     │                     │     │                │
│   Input Text    │────▶│  Text Preprocessing │────▶│  Feature       │
│                 │     │                     │     │  Extraction    │
└─────────────────┘     └─────────────────────┘     └───────┬────────┘
                                                            │
                       ┌────────────────────────────────────┴───────────┐
                       │                                                │
                       ▼                                                ▼
            ┌─────────────────────┐                        ┌─────────────────────┐
            │                     │                        │                     │
            │  Fake News Detector │                        │  Sentiment/Emotion  │
            │  (TF-IDF + Ensemble)│                        │  Analyzer (NLP)     │
            │                     │                        │                     │
            └──────────┬──────────┘                        └──────────┬──────────┘
                       │                                              │
                       └────────────────────┬─────────────────────────┘
                                            │
                                            ▼
                                 ┌─────────────────────┐
                                 │                     │
                                 │    Risk Scorer      │
                                 │  (Combined Analysis)│
                                 │                     │
                                 └──────────┬──────────┘
                                            │
                                            ▼
                                 ┌─────────────────────┐
                                 │  Risk Assessment &  │
                                 │   Recommendations   │
                                 └─────────────────────┘
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
# Full training (uses all data)
python train.py

# Quick training (2000 samples, faster)
python train.py --quick

# Compare multiple models
python train.py --compare
```

### 3. Launch the Dashboard

```bash
streamlit run app.py
```

The dashboard will open at `http://localhost:8501`

## 📊 Dataset

TruthLens uses the **Pakistani Fact-Check Dataset** (`pakistani_dataset_consolidated.csv`) containing ~29,000+ fact-checked claims from multiple Pakistani and South Asian fact-checking organizations.

### Rating Categories

| Rating                   | Risk Level        | Binary Label |
| ------------------------ | ----------------- | ------------ |
| False, Pants on Fire     | High (1.0)        | Fake (1)     |
| Misleading, Mostly False | Medium-High (0.8) | Fake (1)     |
| Half True, Mixture       | Medium (0.5)      | Real (0)     |
| Mostly True              | Low-Medium (0.3)  | Real (0)     |
| True, Correct            | Low (0.0)         | Real (0)     |
| Satire                   | Medium (0.6)      | Fake (1)     |

---

## 📁 Project Structure

```
TruthLens/
├── 📊 Data
│   ├── PolitiFact_fake_news_content.csv    # Fake news dataset
│   └── PolitiFact_real_news_content.csv    # Real news dataset
│
├── 🔧 Core Modules
│   ├── config.py                # Configuration settings
│   ├── data_preprocessing.py    # Data loading & cleaning
│   ├── fake_news_detector.py    # ML classification models
│   ├── sentiment_analyzer.py    # Sentiment & emotion analysis
│   ├── risk_scorer.py           # Combined risk assessment
│   └── utils.py                 # Utility functions
│
├── 🖥️ Application
│   ├── app.py                   # Streamlit web dashboard
│   └── train.py                 # Model training script
│
├── 📂 Generated Folders
│   ├── models/                  # Saved trained models
│   └── outputs/                 # Visualizations & reports
│
└── 📄 Documentation
    ├── requirements.txt         # Python dependencies
    └── README.md               # This file
```

---

## 🧠 AI Technologies & Models

### Fake News Detection

| Technique                | Description                                                                         |
| ------------------------ | ----------------------------------------------------------------------------------- |
| **TF-IDF Vectorization** | Converts text to numerical features using term frequency-inverse document frequency |
| **Ensemble Learning**    | Combines Logistic Regression, Random Forest, and Naive Bayes                        |
| **N-gram Analysis**      | Captures word patterns (unigrams, bigrams, trigrams)                                |

### Sentiment & Emotion Analysis

| Component              | Technology                                            |
| ---------------------- | ----------------------------------------------------- |
| **Sentiment Analysis** | TextBlob for polarity (-1 to +1) and subjectivity     |
| **Emotion Detection**  | Rule-based + Optional Transformer models              |
| **Emotions Detected**  | Anger, Fear, Joy, Sadness, Surprise, Disgust, Neutral |

### Risk Scoring

The risk score combines multiple factors:

```
Risk Score = (Fake News Probability × 0.5) +
             (Negative Sentiment × 0.2) +
             (Emotional Manipulation × 0.3)
```

#### Risk Levels

| Level       | Score Range | Description              |
| ----------- | ----------- | ------------------------ |
| 🟢 LOW      | 0% - 30%    | Content appears reliable |
| 🟡 MEDIUM   | 30% - 60%   | Some concerns detected   |
| 🟠 HIGH     | 60% - 80%   | Exercise caution         |
| 🔴 CRITICAL | 80% - 100%  | Likely misinformation    |

---

## 📊 Features

### Single Text Analysis

- Paste any news article or social media post
- Get instant risk assessment
- View emotion breakdown
- Receive actionable recommendations

### Batch Analysis

- Upload CSV files with multiple texts
- Analyze hundreds of articles at once
- Export results to CSV
- View aggregate statistics

### Interactive Dashboard

- Real-time visualizations
- Risk distribution charts
- Emotion analysis graphs
- Risk factor breakdown

---

## 🔬 How It Works

### 1. Text Preprocessing

```python
# Clean and normalize text
- Remove URLs, HTML tags, special characters
- Convert to lowercase
- Tokenization and feature extraction
```

### 2. Fake News Detection

```python
# TF-IDF + Ensemble Classification
- Extract linguistic patterns
- Apply trained ML model
- Output probability of being fake
```

### 3. Emotion Analysis

```python
# NLP-based emotion detection
- Analyze sentiment (positive/negative/neutral)
- Detect primary emotion
- Calculate emotional manipulation score
```

### 4. Risk Assessment

```python
# Combined risk scoring
- Integrate fake news probability
- Factor in emotional manipulation
- Generate risk level and recommendations
```

---

## 📈 Model Performance

Training on the PolitiFact dataset typically achieves:

| Metric       | Score   |
| ------------ | ------- |
| **Accuracy** | ~85-92% |
| **F1 Score** | ~85-91% |
| **ROC AUC**  | ~90-95% |

_Actual performance depends on dataset size and model configuration_

---

## 🛠️ Configuration

Edit `config.py` to customize:

```python
# Model parameters
MODEL_CONFIG = {
    "batch_size": 16,
    "learning_rate": 2e-5,
    "epochs": 3,
    "test_size": 0.2,
}

# Risk weights
RISK_WEIGHTS = {
    "fake_news_probability": 0.5,
    "negative_sentiment": 0.2,
    "high_emotion_intensity": 0.3,
}
```

---

## 📖 API Usage

```python
from risk_scorer import TruthLensEngine

# Initialize engine
engine = TruthLensEngine()
engine.initialize()

# Analyze text
text = "Your news article here..."
assessment = engine.analyze(text)

# Access results
print(f"Risk Level: {assessment.risk_level.value}")
print(f"Risk Score: {assessment.risk_score:.1%}")
print(f"Fake Probability: {assessment.fake_news_probability:.1%}")
print(f"Dominant Emotion: {assessment.emotion_analysis['dominant_emotion']}")

# Get recommendations
for rec in assessment.recommendations:
    print(rec)
```

---

## 🎯 Use Cases

1. **Media Monitoring**: Track disinformation trends across news sources
2. **Social Media Analysis**: Identify emotionally manipulative viral content
3. **Content Moderation**: Flag high-risk content for human review
4. **Research**: Study patterns in fake news propagation
5. **Education**: Teach media literacy with real examples

---

## ⚠️ Limitations

- Performance depends on training data quality
- May not detect novel misinformation techniques
- Emotion detection has inherent subjectivity
- Best used as a screening tool, not final arbiter

---

## 🔮 Future Enhancements

- [ ] Transformer-based models (BERT, RoBERTa)
- [ ] Multi-language support
- [ ] Source credibility analysis
- [ ] Image/video fake detection
- [ ] Real-time API deployment
- [ ] Browser extension

---

## 📚 References

- [PolitiFact Dataset](https://www.politifact.com/)
- [TextBlob Documentation](https://textblob.readthedocs.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## 👥 Team

**TruthLens** - Hackathon Project

_AI-Based Cyber Security and Disinformation Detection_

---

## 📄 License

This project is developed for educational and research purposes.

---

<p align="center">
  <b>🔍 TruthLens - Seeing Through Disinformation</b>
</p>
