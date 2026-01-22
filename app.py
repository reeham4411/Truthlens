"""
TruthLens Web Dashboard
Interactive Streamlit interface for fake news detection and analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DASHBOARD_CONFIG, RISK_LEVELS, EMOTION_CATEGORIES


# Page configuration
st.set_page_config(
    page_title=DASHBOARD_CONFIG['page_title'],
    page_icon=DASHBOARD_CONFIG['page_icon'],
    layout=DASHBOARD_CONFIG['layout'],
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #1e88e5, #7c4dff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .risk-critical { background-color: #ff1744; color: white; padding: 0.5rem 1rem; border-radius: 5px; }
    .risk-high { background-color: #ff9100; color: white; padding: 0.5rem 1rem; border-radius: 5px; }
    .risk-medium { background-color: #ffc107; color: black; padding: 0.5rem 1rem; border-radius: 5px; }
    .risk-low { background-color: #4caf50; color: white; padding: 0.5rem 1rem; border-radius: 5px; }
    .metric-card {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stTextArea textarea { font-size: 16px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load or initialize models (cached)"""
    try:
        from fake_news_detector import FakeNewsDetector
        from sentiment_analyzer import SentimentEmotionAnalyzer
        from risk_scorer import RiskScorer
        
        # Try to load saved model
        detector = FakeNewsDetector()
        try:
            detector.load_model()
            st.sidebar.success("✅ Fake news model loaded!")
        except:
            st.sidebar.warning("⚠️ No trained model found. Train the model first.")
            detector = None
        
        # Initialize sentiment analyzer
        sentiment_analyzer = SentimentEmotionAnalyzer(use_transformers=False)
        
        # Initialize risk scorer
        risk_scorer = RiskScorer(
            fake_news_detector=detector,
            sentiment_analyzer=sentiment_analyzer
        )
        
        return detector, sentiment_analyzer, risk_scorer
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None


def create_risk_gauge(risk_score: float, risk_level: str) -> go.Figure:
    """Create a gauge chart for risk score"""
    colors = {
        'LOW': '#4caf50',
        'MEDIUM': '#ffc107',
        'HIGH': '#ff9100',
        'CRITICAL': '#ff1744'
    }
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=risk_score * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Risk Score", 'font': {'size': 24}},
        number={'suffix': '%', 'font': {'size': 40}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1},
            'bar': {'color': colors.get(risk_level, '#666')},
            'bgcolor': 'white',
            'borderwidth': 2,
            'bordercolor': '#ccc',
            'steps': [
                {'range': [0, 30], 'color': '#e8f5e9'},
                {'range': [30, 60], 'color': '#fff8e1'},
                {'range': [60, 80], 'color': '#fff3e0'},
                {'range': [80, 100], 'color': '#ffebee'}
            ],
            'threshold': {
                'line': {'color': '#333', 'width': 4},
                'thickness': 0.75,
                'value': risk_score * 100
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig


def create_emotion_chart(emotions: dict) -> go.Figure:
    """Create bar chart for emotions"""
    # Filter out very low values
    filtered_emotions = {k: v for k, v in emotions.items() if v > 0.01}
    
    if not filtered_emotions:
        filtered_emotions = {'neutral': 1.0}
    
    df = pd.DataFrame({
        'Emotion': list(filtered_emotions.keys()),
        'Score': list(filtered_emotions.values())
    })
    df = df.sort_values('Score', ascending=True)
    
    colors = {
        'anger': '#ff1744',
        'fear': '#ff9100',
        'disgust': '#9c27b0',
        'sadness': '#2196f3',
        'surprise': '#ffc107',
        'joy': '#4caf50',
        'neutral': '#9e9e9e'
    }
    
    fig = px.bar(
        df,
        x='Score',
        y='Emotion',
        orientation='h',
        color='Emotion',
        color_discrete_map=colors
    )
    
    fig.update_layout(
        title="Emotion Analysis",
        showlegend=False,
        height=300,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis_title="Score",
        yaxis_title=""
    )
    
    return fig


def create_risk_factors_chart(risk_factors: dict) -> go.Figure:
    """Create pie chart for risk factor contributions"""
    contributions = {
        'Fake News': risk_factors.get('fake_news_contribution', 0),
        'Negative Sentiment': risk_factors.get('negative_sentiment_contribution', 0),
        'Emotional Manipulation': risk_factors.get('emotion_manipulation_contribution', 0),
        'Subjectivity': risk_factors.get('subjectivity_bonus', 0)
    }
    
    # Filter out zero values
    contributions = {k: v for k, v in contributions.items() if v > 0.01}
    
    if not contributions:
        contributions = {'No significant risk factors': 1}
    
    fig = px.pie(
        values=list(contributions.values()),
        names=list(contributions.keys()),
        title="Risk Factor Breakdown",
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig


def analyze_text(text: str, risk_scorer) -> dict:
    """Analyze text and return results"""
    if risk_scorer is None:
        return None
    
    assessment = risk_scorer.assess(text)
    return assessment


def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 TruthLens</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Fake News Detection & Emotional Analysis</p>', 
                unsafe_allow_html=True)
    
    # Load models
    detector, sentiment_analyzer, risk_scorer = load_models()
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        st.subheader("About TruthLens")
        st.write("""
        TruthLens combines fake news detection with sentiment 
        and emotion analysis to identify potentially harmful 
        misinformation that uses emotional manipulation.
        """)
        
        st.subheader("Risk Levels")
        st.markdown("🟢 **LOW** (0-30%): Content appears reliable")
        st.markdown("🟡 **MEDIUM** (30-60%): Some concerns detected")
        st.markdown("🟠 **HIGH** (60-80%): Exercise caution")
        st.markdown("🔴 **CRITICAL** (80-100%): Likely misinformation")
        
        st.divider()
        
        st.subheader("Model Status")
        if detector and detector.is_trained:
            st.success("Fake News Model: Loaded ✅")
        else:
            st.warning("Fake News Model: Not trained ⚠️")
            st.info("Run `python train.py` to train the model")
    
    # Main content area
    tab1, tab2, tab3 = st.tabs(["📝 Analyze Text", "📊 Batch Analysis", "📈 Dashboard"])
    
    # Tab 1: Single Text Analysis
    with tab1:
        st.subheader("Enter text to analyze")
        
        # Example texts for quick testing
        example_texts = {
            "Select an example...": "",
            "Neutral News": "The Federal Reserve announced a 0.25% interest rate increase today, in line with market expectations. Economists predict moderate economic growth for the next quarter.",
            "Sensational Content": "BREAKING: You won't BELIEVE what the government is HIDING from you! Share before they DELETE this! The truth will SHOCK you!",
            "Emotional Manipulation": "This is absolutely TERRIFYING! Our children are in DANGER and nobody is doing anything about it! Wake up people before it's too late!",
            "Factual Report": "According to the latest census data, the city's population grew by 2.3% over the past decade, with most growth occurring in suburban areas."
        }
        
        selected_example = st.selectbox("Or choose an example:", list(example_texts.keys()))
        
        user_text = st.text_area(
            "Paste article or text here:",
            value=example_texts[selected_example],
            height=200,
            placeholder="Enter the news article or social media content you want to analyze..."
        )
        
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            analyze_button = st.button("🔍 Analyze Content", use_container_width=True, type="primary")
        
        if analyze_button and user_text.strip():
            with st.spinner("Analyzing content..."):
                assessment = analyze_text(user_text, risk_scorer)
                
                if assessment:
                    # Risk level banner
                    risk_level = assessment.risk_level.value
                    risk_colors = {
                        'LOW': '🟢',
                        'MEDIUM': '🟡',
                        'HIGH': '🟠',
                        'CRITICAL': '🔴'
                    }
                    
                    st.markdown("---")
                    st.subheader(f"{risk_colors[risk_level]} Risk Level: {risk_level}")
                    
                    # Metrics row
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric(
                            "Risk Score",
                            f"{assessment.risk_score:.1%}",
                            delta=None
                        )
                    
                    with col2:
                        fake_label = "FAKE" if assessment.fake_news_prediction == 1 else "REAL"
                        st.metric(
                            "Classification",
                            fake_label,
                            delta=f"{assessment.fake_news_probability:.1%} confidence"
                        )
                    
                    with col3:
                        sentiment_label = assessment.sentiment_analysis.get('sentiment_label', 'N/A')
                        st.metric(
                            "Sentiment",
                            sentiment_label.capitalize(),
                            delta=f"{assessment.sentiment_analysis.get('polarity', 0):.2f}"
                        )
                    
                    with col4:
                        emotion = assessment.emotion_analysis.get('dominant_emotion', 'N/A')
                        st.metric(
                            "Dominant Emotion",
                            emotion.capitalize(),
                            delta=None
                        )
                    
                    # Charts row
                    st.markdown("---")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig = create_risk_gauge(assessment.risk_score, risk_level)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        emotions = assessment.emotion_analysis.get('emotions', {})
                        fig = create_emotion_chart(emotions)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Risk factors
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("📊 Risk Factor Breakdown")
                        fig = create_risk_factors_chart(assessment.risk_factors)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        st.subheader("📋 Recommendations")
                        for rec in assessment.recommendations:
                            st.markdown(f"- {rec}")
                    
                    # Detailed analysis
                    with st.expander("🔬 Detailed Analysis"):
                        st.json(assessment.to_dict())
                else:
                    st.error("Could not analyze text. Please check if the model is properly loaded.")
        
        elif analyze_button:
            st.warning("Please enter some text to analyze.")
    
    # Tab 2: Batch Analysis
    with tab2:
        st.subheader("Batch Analysis")
        st.write("Upload a CSV file with a 'text' column for batch analysis.")
        
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                
                if 'text' not in df.columns:
                    st.error("CSV must contain a 'text' column")
                else:
                    st.write(f"Loaded {len(df)} records")
                    st.dataframe(df.head())
                    
                    if st.button("🔍 Analyze All", type="primary"):
                        with st.spinner(f"Analyzing {len(df)} texts..."):
                            results = []
                            progress_bar = st.progress(0)
                            
                            for i, row in df.iterrows():
                                assessment = analyze_text(str(row['text']), risk_scorer)
                                if assessment:
                                    results.append({
                                        'text_preview': str(row['text'])[:100] + '...',
                                        'risk_score': assessment.risk_score,
                                        'risk_level': assessment.risk_level.value,
                                        'fake_probability': assessment.fake_news_probability,
                                        'sentiment': assessment.sentiment_analysis.get('sentiment_label', 'N/A'),
                                        'dominant_emotion': assessment.emotion_analysis.get('dominant_emotion', 'N/A')
                                    })
                                progress_bar.progress((i + 1) / len(df))
                            
                            if results:
                                results_df = pd.DataFrame(results)
                                
                                # Summary statistics
                                st.subheader("📊 Summary Statistics")
                                col1, col2, col3 = st.columns(3)
                                
                                with col1:
                                    avg_risk = results_df['risk_score'].mean()
                                    st.metric("Average Risk Score", f"{avg_risk:.1%}")
                                
                                with col2:
                                    high_risk_count = len(results_df[results_df['risk_level'].isin(['HIGH', 'CRITICAL'])])
                                    st.metric("High Risk Content", f"{high_risk_count} items")
                                
                                with col3:
                                    fake_count = len(results_df[results_df['fake_probability'] > 0.5])
                                    st.metric("Likely Fake", f"{fake_count} items")
                                
                                # Risk distribution chart
                                st.subheader("Risk Distribution")
                                risk_counts = results_df['risk_level'].value_counts()
                                fig = px.pie(
                                    values=risk_counts.values,
                                    names=risk_counts.index,
                                    color=risk_counts.index,
                                    color_discrete_map={
                                        'LOW': '#4caf50',
                                        'MEDIUM': '#ffc107',
                                        'HIGH': '#ff9100',
                                        'CRITICAL': '#ff1744'
                                    }
                                )
                                st.plotly_chart(fig, use_container_width=True)
                                
                                # Results table
                                st.subheader("Detailed Results")
                                st.dataframe(results_df, use_container_width=True)
                                
                                # Download button
                                csv = results_df.to_csv(index=False)
                                st.download_button(
                                    label="📥 Download Results CSV",
                                    data=csv,
                                    file_name="truthlens_analysis_results.csv",
                                    mime="text/csv"
                                )
            except Exception as e:
                st.error(f"Error processing file: {e}")
    
    # Tab 3: Dashboard
    with tab3:
        st.subheader("📈 TruthLens Dashboard")
        st.write("Overview of the disinformation detection system")
        
        # Info cards
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h3>🎯 Fake News Detection</h3>
                <p>Machine learning model trained on real and fake news datasets to identify misinformation patterns.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="metric-card">
                <h3>😊😠 Emotion Analysis</h3>
                <p>NLP-based emotion detection to identify content designed to provoke fear, anger, or anxiety.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="metric-card">
                <h3>⚠️ Risk Scoring</h3>
                <p>Combined risk assessment considering both factual accuracy and emotional manipulation potential.</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # System architecture
        st.subheader("System Architecture")
        st.markdown("""
        ```
        ┌─────────────────┐     ┌─────────────────────┐     ┌────────────────┐
        │                 │     │                     │     │                │
        │   Input Text    │────▶│  Text Preprocessing │────▶│  Feature       │
        │                 │     │                     │     │  Extraction    │
        └─────────────────┘     └─────────────────────┘     └───────┬────────┘
                                                                    │
                           ┌────────────────────────────────────────┴───────────────────────┐
                           │                                                                │
                           ▼                                                                ▼
                ┌─────────────────────┐                                        ┌─────────────────────┐
                │                     │                                        │                     │
                │  Fake News Detector │                                        │  Emotion Analyzer   │
                │  (ML Classification)│                                        │  (NLP Sentiment)    │
                │                     │                                        │                     │
                └──────────┬──────────┘                                        └──────────┬──────────┘
                           │                                                              │
                           └────────────────────────┬─────────────────────────────────────┘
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
                                         │                     │
                                         │   Risk Assessment   │
                                         │   & Recommendations │
                                         │                     │
                                         └─────────────────────┘
        ```
        """)
        
        st.subheader("📚 How to Use")
        st.markdown("""
        1. **Train the Model**: Run `python train.py` to train the fake news detection model on the provided dataset.
        2. **Analyze Single Text**: Go to the "Analyze Text" tab and paste any news article or social media content.
        3. **Batch Analysis**: Upload a CSV file with multiple texts for bulk analysis.
        4. **Review Results**: Check the risk score, emotional analysis, and follow recommendations.
        """)
        
        st.subheader("🔬 Technologies Used")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Machine Learning**
            - TF-IDF Vectorization
            - Logistic Regression
            - Random Forest
            - Ensemble Methods
            """)
        
        with col2:
            st.markdown("""
            **NLP & Sentiment**
            - TextBlob Sentiment
            - Rule-based Emotion Detection
            - Transformer Models (optional)
            """)


if __name__ == "__main__":
    main()
