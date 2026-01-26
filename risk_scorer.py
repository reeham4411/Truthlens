"""
TruthLens Risk Scoring System
Combines fake news detection with sentiment/emotion analysis
to generate comprehensive risk assessments
"""

import numpy as np
import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import json

from config import RISK_WEIGHTS, EMOTION_RISK_MULTIPLIERS, RISK_LEVELS


def detect_scam_indicators(text: str) -> Dict:
    """
    Detect financial scam and misinformation indicators in text
    """
    if not isinstance(text, str):
        return {'scam_score': 0.0, 'indicators': []}
    
    text_lower = text.lower()
    indicators = []
    score = 0.0
    
    # Financial/Investment scam patterns
    if re.search(r'(invest|earn|make)\s*(money|rs|lakh|crore|\d+)', text_lower):
        indicators.append("Investment/money-making claims")
        score += 0.25
    
    if re.search(r'(quantum\s*ai|trading\s*platform|crypto|bitcoin)', text_lower):
        indicators.append("Cryptocurrency/AI trading scam keywords")
        score += 0.3
    
    if re.search(r'(government|parliament|pm|state).*?(scheme|backing|official|grant)', text_lower):
        indicators.append("Fake government scheme claims")
        score += 0.25
    
    if re.search(r'(rs\.?|rupee)\s*\d+.*(lakh|crore|thousand)', text_lower):
        indicators.append("Specific monetary claims")
        score += 0.2
    
    if re.search(r'(guaranteed|100%|risk.?free|double\s*your)', text_lower):
        indicators.append("Unrealistic guarantees")
        score += 0.25
    
    # Sensationalism patterns  
    if re.search(r'(shocking|unbelievable|you\s*won\'?t\s*believe|secret|exposed)', text_lower):
        indicators.append("Sensationalist language")
        score += 0.15
    
    # Urgency tactics
    if re.search(r'(limited\s*time|act\s*now|hurry|last\s*chance|expires?)', text_lower):
        indicators.append("Urgency/pressure tactics")
        score += 0.15
    
    return {
        'scam_score': min(score, 1.0),
        'indicators': indicators
    }


class RiskLevel(Enum):
    """Risk level classifications"""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class RiskAssessment:
    """Data class for risk assessment results"""
    text: str
    fake_news_probability: float
    fake_news_prediction: int
    sentiment_analysis: Dict
    emotion_analysis: Dict
    risk_score: float
    risk_level: RiskLevel
    risk_factors: Dict
    recommendations: List[str]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        result = {
            'text_preview': self.text[:200] + '...' if len(self.text) > 200 else self.text,
            'fake_news_probability': round(self.fake_news_probability, 4),
            'fake_news_prediction': 'FAKE' if self.fake_news_prediction == 1 else 'REAL',
            'sentiment': self.sentiment_analysis,
            'emotion': self.emotion_analysis,
            'risk_score': round(self.risk_score, 4),
            'risk_level': self.risk_level.value,
            'risk_factors': self.risk_factors,
            'recommendations': self.recommendations
        }
        # Add scam detection info if present
        if 'scam_score' in self.risk_factors:
            result['scam_detection'] = {
                'scam_score': round(self.risk_factors.get('scam_score', 0), 4),
                'indicators': self.risk_factors.get('scam_indicators', [])
            }
        return result
    
    def to_json(self) -> str:
        """Convert to JSON string"""
        return json.dumps(self.to_dict(), indent=2)


class RiskScorer:
    """
    Comprehensive risk scoring system that combines:
    - Fake news detection probability
    - Sentiment analysis (negative sentiment = higher risk)
    - Emotion analysis (fear, anger = higher risk)
    - Emotional manipulation indicators
    """
    
    def __init__(self, fake_news_detector=None, sentiment_analyzer=None):
        """
        Initialize the risk scorer
        
        Args:
            fake_news_detector: Trained FakeNewsDetector instance
            sentiment_analyzer: SentimentEmotionAnalyzer instance
        """
        self.fake_news_detector = fake_news_detector
        self.sentiment_analyzer = sentiment_analyzer
        self.weights = RISK_WEIGHTS.copy()
    
    def set_detector(self, detector):
        """Set the fake news detector"""
        self.fake_news_detector = detector
    
    def set_sentiment_analyzer(self, analyzer):
        """Set the sentiment analyzer"""
        self.sentiment_analyzer = analyzer
    
    def calculate_risk_score(self, 
                            fake_prob: float,
                            sentiment: Dict,
                            emotion: Dict) -> Tuple[float, Dict]:
        """
        Calculate comprehensive risk score
        
        Args:
            fake_prob: Probability of being fake news (0-1)
            sentiment: Sentiment analysis results
            emotion: Emotion analysis results
            
        Returns:
            Tuple of (risk_score, risk_factors)
        """
        risk_factors = {}
        
        # Factor 1: Fake news probability (weighted heavily)
        fake_news_risk = fake_prob * self.weights['fake_news_probability']
        risk_factors['fake_news_contribution'] = round(fake_news_risk, 4)
        
        # Factor 2: Negative sentiment
        polarity = sentiment.get('polarity', 0)
        # Convert polarity (-1 to 1) to risk score (0 to 1)
        # Negative polarity = higher risk
        sentiment_risk = max(0, -polarity) * self.weights['negative_sentiment']
        risk_factors['negative_sentiment_contribution'] = round(sentiment_risk, 4)
        
        # Factor 3: Emotional manipulation
        emotions = emotion.get('emotions', {})
        emotion_intensity = emotion.get('emotion_intensity', 0)
        
        # Calculate weighted emotion risk
        emotion_risk = 0
        for emo, score in emotions.items():
            multiplier = EMOTION_RISK_MULTIPLIERS.get(emo, 1.0)
            # Higher multiplier for dangerous emotions (anger, fear)
            if multiplier > 1.0:
                emotion_risk += score * (multiplier - 1.0)
        
        # Add intensity factor
        emotion_risk = (emotion_risk + emotion_intensity) / 2
        emotion_risk *= self.weights['high_emotion_intensity']
        risk_factors['emotion_manipulation_contribution'] = round(emotion_risk, 4)
        
        # Factor 4: Subjectivity bonus (highly subjective content is riskier)
        subjectivity = sentiment.get('subjectivity', 0)
        subjectivity_bonus = subjectivity * 0.1  # Small additional weight
        risk_factors['subjectivity_bonus'] = round(subjectivity_bonus, 4)
        
        # Calculate total risk score
        total_risk = fake_news_risk + sentiment_risk + emotion_risk + subjectivity_bonus
        
        # Normalize to 0-1 range
        total_risk = min(max(total_risk, 0), 1)
        
        # Store dominant emotion as a factor
        risk_factors['dominant_emotion'] = emotion.get('dominant_emotion', 'unknown')
        risk_factors['sentiment_label'] = sentiment.get('sentiment_label', 'unknown')
        
        return total_risk, risk_factors
    
    def determine_risk_level(self, risk_score: float) -> RiskLevel:
        """Determine risk level based on score"""
        for level, (low, high) in RISK_LEVELS.items():
            if low <= risk_score < high:
                return RiskLevel(level)
        return RiskLevel.CRITICAL if risk_score >= 0.8 else RiskLevel.LOW
    
    def generate_recommendations(self, 
                                 risk_level: RiskLevel,
                                 risk_factors: Dict,
                                 fake_prob: float,
                                 scam_indicators: Dict = None) -> List[str]:
        """Generate actionable recommendations based on risk assessment"""
        recommendations = []
        
        # Check for scam indicators first
        if scam_indicators and scam_indicators.get('indicators'):
            recommendations.append("🚨 SCAM/FRAUD INDICATORS DETECTED:")
            for indicator in scam_indicators['indicators'][:5]:
                recommendations.append(f"   • {indicator}")
        
        # Based on overall risk level
        if risk_level == RiskLevel.CRITICAL:
            recommendations.append("⚠️ HIGH PRIORITY: This content requires immediate review")
            recommendations.append("🔍 Verify all claims through multiple reliable sources")
            recommendations.append("🚫 Do not share until verified")
        elif risk_level == RiskLevel.HIGH:
            recommendations.append("⚠️ Exercise caution with this content")
            recommendations.append("🔍 Cross-reference key claims before sharing")
        elif risk_level == RiskLevel.MEDIUM:
            recommendations.append("ℹ️ Some concerns detected - verify before sharing")
        else:
            recommendations.append("✅ Content appears relatively low-risk")
        
        # Based on fake news probability
        if fake_prob > 0.7:
            recommendations.append("📰 High probability of misinformation - seek primary sources")
        elif fake_prob > 0.5:
            recommendations.append("📰 Content may contain inaccuracies - fact-check recommended")
        
        # Based on emotional factors
        dominant_emotion = risk_factors.get('dominant_emotion', 'neutral')
        if dominant_emotion in ['anger', 'fear']:
            recommendations.append(f"🎭 Content uses {dominant_emotion}-inducing language - may be emotionally manipulative")
        
        # Based on sentiment
        if risk_factors.get('sentiment_label') == 'negative':
            recommendations.append("😠 Strongly negative tone detected - check for bias")
        
        # Based on emotional manipulation
        if risk_factors.get('emotion_manipulation_contribution', 0) > 0.2:
            recommendations.append("🎯 High emotional manipulation detected - content may be designed to provoke")
        
        return recommendations
    
    def assess(self, text: str) -> RiskAssessment:
        """
        Perform complete risk assessment on text
        
        Args:
            text: Text to assess
            
        Returns:
            RiskAssessment object with complete analysis
        """
        # Detect scam indicators first
        scam_analysis = detect_scam_indicators(text)
        scam_score = scam_analysis['scam_score']
        
        # Get fake news prediction
        if self.fake_news_detector and self.fake_news_detector.is_trained:
            prediction, probability = self.fake_news_detector.predict(text)
            fake_pred = int(prediction[0])
            fake_prob = float(probability[0])
        else:
            # Default values if detector not available
            fake_pred = 0
            fake_prob = 0.5
        
        # Boost fake probability if scam indicators detected
        if scam_score > 0.3:
            # Significant scam indicators found
            adjusted_prob = max(fake_prob, scam_score * 0.8 + fake_prob * 0.2)
            fake_prob = min(adjusted_prob, 1.0)
            fake_pred = 1  # Mark as fake if strong scam indicators
        
        # Get sentiment and emotion analysis
        if self.sentiment_analyzer:
            analysis = self.sentiment_analyzer.analyze(text)
            sentiment = analysis.get('sentiment', {})
            emotion = analysis.get('emotion', {})
        else:
            sentiment = {'polarity': 0, 'subjectivity': 0.5, 'sentiment_label': 'neutral'}
            emotion = {'emotions': {'neutral': 1.0}, 'dominant_emotion': 'neutral', 
                      'emotion_intensity': 0}
        
        # Calculate risk score
        risk_score, risk_factors = self.calculate_risk_score(fake_prob, sentiment, emotion)
        
        # Add scam indicators to risk factors
        risk_factors['scam_score'] = scam_score
        risk_factors['scam_indicators'] = scam_analysis['indicators']
        
        # Boost risk score if scam detected
        if scam_score > 0.3:
            risk_score = min(risk_score + scam_score * 0.3, 1.0)
        
        # Determine risk level
        risk_level = self.determine_risk_level(risk_score)
        
        # If scam score is high, escalate risk level
        if scam_score > 0.5 and risk_level.value not in ['CRITICAL', 'HIGH']:
            risk_level = RiskLevel.HIGH
        
        # Generate recommendations
        recommendations = self.generate_recommendations(risk_level, risk_factors, fake_prob, scam_analysis)
        
        return RiskAssessment(
            text=text,
            fake_news_probability=fake_prob,
            fake_news_prediction=fake_pred,
            sentiment_analysis=sentiment,
            emotion_analysis=emotion,
            risk_score=risk_score,
            risk_level=risk_level,
            risk_factors=risk_factors,
            recommendations=recommendations
        )
    
    def assess_batch(self, texts: List[str]) -> List[RiskAssessment]:
        """Assess multiple texts"""
        return [self.assess(text) for text in texts]
    
    def get_risk_distribution(self, assessments: List[RiskAssessment]) -> Dict:
        """
        Get distribution of risk levels from multiple assessments
        
        Args:
            assessments: List of RiskAssessment objects
            
        Returns:
            Dictionary with risk level counts and percentages
        """
        distribution = {level.value: 0 for level in RiskLevel}
        
        for assessment in assessments:
            distribution[assessment.risk_level.value] += 1
        
        total = len(assessments)
        percentages = {k: round(v / total * 100, 2) if total > 0 else 0 
                      for k, v in distribution.items()}
        
        return {
            'counts': distribution,
            'percentages': percentages,
            'total': total,
            'avg_risk_score': round(np.mean([a.risk_score for a in assessments]), 4) if assessments else 0
        }


class TruthLensEngine:
    """
    Main TruthLens engine that orchestrates all components
    """
    
    def __init__(self):
        self.fake_news_detector = None
        self.sentiment_analyzer = None
        self.risk_scorer = None
        self.is_initialized = False
    
    def initialize(self, 
                   fake_news_detector=None,
                   sentiment_analyzer=None,
                   load_saved_model: bool = True):
        """
        Initialize the TruthLens engine with all components
        
        Args:
            fake_news_detector: Pre-trained detector (optional)
            sentiment_analyzer: Sentiment analyzer (optional)
            load_saved_model: Whether to load saved model from disk
        """
        # Initialize fake news detector
        if fake_news_detector:
            self.fake_news_detector = fake_news_detector
        elif load_saved_model:
            try:
                from fake_news_detector import FakeNewsDetector
                self.fake_news_detector = FakeNewsDetector()
                self.fake_news_detector.load_model()
            except Exception as e:
                print(f"Could not load saved model: {e}")
                self.fake_news_detector = None
        
        # Initialize sentiment analyzer
        if sentiment_analyzer:
            self.sentiment_analyzer = sentiment_analyzer
        else:
            try:
                from sentiment_analyzer import SentimentEmotionAnalyzer
                self.sentiment_analyzer = SentimentEmotionAnalyzer(use_transformers=False)
            except Exception as e:
                print(f"Could not initialize sentiment analyzer: {e}")
                self.sentiment_analyzer = None
        
        # Initialize risk scorer
        self.risk_scorer = RiskScorer(
            fake_news_detector=self.fake_news_detector,
            sentiment_analyzer=self.sentiment_analyzer
        )
        
        self.is_initialized = True
        print("TruthLens Engine initialized!")
    
    def analyze(self, text: str) -> RiskAssessment:
        """
        Analyze text for fake news and emotional manipulation
        
        Args:
            text: Text to analyze
            
        Returns:
            Complete RiskAssessment
        """
        if not self.is_initialized:
            self.initialize()
        
        return self.risk_scorer.assess(text)
    
    def analyze_batch(self, texts: List[str]) -> List[RiskAssessment]:
        """Analyze multiple texts"""
        if not self.is_initialized:
            self.initialize()
        
        return self.risk_scorer.assess_batch(texts)
    
    def get_summary(self, assessments: List[RiskAssessment]) -> Dict:
        """Get summary statistics for multiple assessments"""
        return self.risk_scorer.get_risk_distribution(assessments)


def quick_analyze(text: str) -> Dict:
    """
    Quick analysis function for single text
    
    Args:
        text: Text to analyze
        
    Returns:
        Dictionary with analysis results
    """
    engine = TruthLensEngine()
    engine.initialize(load_saved_model=True)
    assessment = engine.analyze(text)
    return assessment.to_dict()


if __name__ == "__main__":
    # Test the risk scoring system
    test_texts = [
        "Scientists have confirmed that the new vaccine is safe and effective after extensive clinical trials.",
        "SHOCKING: Government HIDING truth about 5G towers causing illness! Share before they delete this!",
        "The quarterly earnings report shows a 3% increase in revenue, meeting analyst expectations.",
        "You won't BELIEVE what this celebrity did! The truth will make you ANGRY!",
        "Breaking: Massive fraud exposed! The elite don't want you to know this secret!"
    ]
    
    print("="*70)
    print("TRUTHLENS RISK ASSESSMENT DEMO")
    print("="*70)
    
    # Initialize with rule-based sentiment (no heavy models needed for demo)
    from sentiment_analyzer import SentimentEmotionAnalyzer
    
    sentiment_analyzer = SentimentEmotionAnalyzer(use_transformers=False)
    
    # Create risk scorer without trained fake news detector for demo
    scorer = RiskScorer(sentiment_analyzer=sentiment_analyzer)
    
    for i, text in enumerate(test_texts, 1):
        print(f"\n{'='*70}")
        print(f"TEXT {i}: {text[:60]}...")
        print('='*70)
        
        # Manual analysis since we don't have trained detector
        sentiment_result = sentiment_analyzer.analyze(text)
        sentiment = sentiment_result['sentiment']
        emotion = sentiment_result['emotion']
        
        # Simulate fake news probability based on sensationalism
        sensational_words = ['shocking', 'breaking', 'secret', 'truth', 'believe', 
                           'hiding', 'exposed', 'angry', 'delete']
        text_lower = text.lower()
        sensational_count = sum(1 for w in sensational_words if w in text_lower)
        caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
        fake_prob = min(0.9, (sensational_count * 0.15) + (caps_ratio * 2))
        
        # Calculate risk
        risk_score, risk_factors = scorer.calculate_risk_score(fake_prob, sentiment, emotion)
        risk_level = scorer.determine_risk_level(risk_score)
        recommendations = scorer.generate_recommendations(risk_level, risk_factors, fake_prob)
        
        print(f"\n📊 ANALYSIS RESULTS:")
        print(f"   Fake News Probability: {fake_prob:.2%}")
        print(f"   Sentiment: {sentiment['sentiment_label']} (polarity: {sentiment['polarity']:.2f})")
        print(f"   Dominant Emotion: {emotion['dominant_emotion']}")
        print(f"   Emotion Intensity: {emotion['emotion_intensity']:.2f}")
        print(f"\n🎯 RISK ASSESSMENT:")
        print(f"   Risk Score: {risk_score:.2%}")
        print(f"   Risk Level: {risk_level.value}")
        print(f"\n📋 RECOMMENDATIONS:")
        for rec in recommendations:
            print(f"   {rec}")
