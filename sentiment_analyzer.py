"""
TruthLens Sentiment and Emotion Analysis Module
Analyzes emotional content and psychological impact of text
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from config import EMOTION_CATEGORIES, EMOTION_RISK_MULTIPLIERS

# Try importing TextBlob for basic sentiment
try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False

# Try importing transformers for advanced emotion detection
try:
    import torch
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class BasicSentimentAnalyzer:
    """
    Basic sentiment analysis using TextBlob
    Works without GPU or heavy dependencies
    """
    
    def __init__(self):
        if not TEXTBLOB_AVAILABLE:
            raise ImportError("TextBlob is required. Install with: pip install textblob")
    
    def analyze(self, text: str) -> Dict:
        """
        Analyze sentiment of text
        
        Returns:
            Dictionary with polarity (-1 to 1) and subjectivity (0 to 1)
        """
        if not isinstance(text, str) or len(text) == 0:
            return {'polarity': 0.0, 'subjectivity': 0.0, 'sentiment_label': 'neutral'}
        
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Determine sentiment label
        if polarity > 0.1:
            sentiment_label = 'positive'
        elif polarity < -0.1:
            sentiment_label = 'negative'
        else:
            sentiment_label = 'neutral'
        
        return {
            'polarity': polarity,
            'subjectivity': subjectivity,
            'sentiment_label': sentiment_label
        }
    
    def analyze_batch(self, texts: List[str]) -> List[Dict]:
        """Analyze sentiment for multiple texts"""
        return [self.analyze(text) for text in texts]


class EmotionAnalyzer:
    """
    Advanced emotion analysis using transformer models
    Detects emotions like anger, fear, joy, sadness, etc.
    """
    
    def __init__(self, model_name: str = "j-hartmann/emotion-english-distilroberta-base"):
        self.model_name = model_name
        self.pipeline = None
        self.is_loaded = False
        
    def _load_model(self):
        """Lazily load the emotion detection model"""
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers library required. Install with: pip install transformers torch")
        
        try:
            print(f"Loading emotion model: {self.model_name}")
            self.pipeline = pipeline(
                "text-classification",
                model=self.model_name,
                top_k=None,  # Return all emotion scores
                device=0 if torch.cuda.is_available() else -1
            )
            self.is_loaded = True
            print("Emotion model loaded successfully!")
        except Exception as e:
            print(f"Warning: Could not load emotion model: {e}")
            print("Falling back to rule-based emotion detection")
            self.is_loaded = False
    
    def analyze(self, text: str) -> Dict:
        """
        Analyze emotions in text
        
        Returns:
            Dictionary with emotion scores and dominant emotion
        """
        if not isinstance(text, str) or len(text.strip()) == 0:
            return self._empty_result()
        
        # Try transformer-based analysis first
        if TRANSFORMERS_AVAILABLE:
            if not self.is_loaded:
                self._load_model()
            
            if self.is_loaded:
                try:
                    # Truncate text for model
                    text_truncated = text[:512]
                    results = self.pipeline(text_truncated)[0]
                    
                    # Convert to standardized format
                    emotions = {r['label'].lower(): r['score'] for r in results}
                    dominant_emotion = max(emotions, key=emotions.get)
                    
                    return {
                        'emotions': emotions,
                        'dominant_emotion': dominant_emotion,
                        'dominant_score': emotions[dominant_emotion],
                        'emotion_intensity': self._calculate_intensity(emotions)
                    }
                except Exception as e:
                    print(f"Emotion analysis error: {e}")
        
        # Fallback to rule-based analysis
        return self._rule_based_emotion(text)
    
    def _rule_based_emotion(self, text: str) -> Dict:
        """
        Simple rule-based emotion detection
        Used as fallback when transformer model is unavailable
        """
        text_lower = text.lower()
        
        # Emotion keyword dictionaries
        emotion_keywords = {
            'anger': ['angry', 'furious', 'outraged', 'hate', 'disgusted', 'infuriated', 
                     'enraged', 'mad', 'hostile', 'irritated', 'annoyed'],
            'fear': ['afraid', 'scared', 'terrified', 'worried', 'anxious', 'panic',
                    'frightened', 'alarmed', 'threatened', 'danger', 'crisis'],
            'joy': ['happy', 'excited', 'delighted', 'thrilled', 'wonderful', 'amazing',
                   'fantastic', 'great', 'love', 'pleased', 'grateful'],
            'sadness': ['sad', 'depressed', 'disappointed', 'heartbroken', 'tragic',
                       'grief', 'sorrow', 'miserable', 'devastated', 'unhappy'],
            'surprise': ['shocked', 'surprised', 'amazed', 'stunned', 'astonished',
                        'unexpected', 'unbelievable', 'incredible', 'breaking'],
            'disgust': ['disgusting', 'revolting', 'gross', 'awful', 'terrible',
                       'horrible', 'repulsive', 'sickening', 'appalling'],
        }
        
        # Count emotion keywords
        emotion_scores = {}
        total_matches = 0
        
        for emotion, keywords in emotion_keywords.items():
            count = sum(1 for word in keywords if word in text_lower)
            emotion_scores[emotion] = count
            total_matches += count
        
        # Normalize scores
        if total_matches > 0:
            emotion_scores = {k: v / total_matches for k, v in emotion_scores.items()}
        else:
            emotion_scores = {k: 0.0 for k in emotion_keywords.keys()}
            emotion_scores['neutral'] = 1.0
        
        # Add neutral if no strong emotions detected
        max_score = max(emotion_scores.values())
        if max_score < 0.2:
            emotion_scores['neutral'] = 1.0 - max_score
        else:
            emotion_scores['neutral'] = 0.0
        
        # Find dominant emotion
        dominant_emotion = max(emotion_scores, key=emotion_scores.get)
        
        return {
            'emotions': emotion_scores,
            'dominant_emotion': dominant_emotion,
            'dominant_score': emotion_scores[dominant_emotion],
            'emotion_intensity': self._calculate_intensity(emotion_scores)
        }
    
    def _calculate_intensity(self, emotions: Dict[str, float]) -> float:
        """
        Calculate overall emotional intensity
        Higher values indicate more emotionally charged content
        """
        # Exclude neutral from intensity calculation
        non_neutral = {k: v for k, v in emotions.items() if k != 'neutral'}
        
        if not non_neutral:
            return 0.0
        
        # Calculate weighted intensity based on emotion risk multipliers
        intensity = 0.0
        for emotion, score in non_neutral.items():
            multiplier = EMOTION_RISK_MULTIPLIERS.get(emotion, 1.0)
            intensity += score * multiplier
        
        # Normalize to 0-1 range
        return min(intensity, 1.0)
    
    def _empty_result(self) -> Dict:
        """Return empty emotion result"""
        return {
            'emotions': {'neutral': 1.0},
            'dominant_emotion': 'neutral',
            'dominant_score': 1.0,
            'emotion_intensity': 0.0
        }
    
    def analyze_batch(self, texts: List[str], batch_size: int = 16) -> List[Dict]:
        """Analyze emotions for multiple texts"""
        results = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            batch_results = [self.analyze(text) for text in batch]
            results.extend(batch_results)
        
        return results


class SentimentEmotionAnalyzer:
    """
    Combined sentiment and emotion analyzer
    Provides comprehensive emotional analysis of text
    """
    
    def __init__(self, use_transformers: bool = True):
        """
        Initialize the analyzer
        
        Args:
            use_transformers: Whether to use transformer models (requires more resources)
        """
        self.use_transformers = use_transformers
        self.sentiment_analyzer = None
        self.emotion_analyzer = None
        self._initialize_analyzers()
    
    def _initialize_analyzers(self):
        """Initialize sentiment and emotion analyzers"""
        # Initialize basic sentiment analyzer
        if TEXTBLOB_AVAILABLE:
            self.sentiment_analyzer = BasicSentimentAnalyzer()
        else:
            print("Warning: TextBlob not available. Basic sentiment analysis disabled.")
        
        # Initialize emotion analyzer
        if self.use_transformers and TRANSFORMERS_AVAILABLE:
            self.emotion_analyzer = EmotionAnalyzer()
        else:
            # Use rule-based emotion analyzer
            self.emotion_analyzer = EmotionAnalyzer()
            self.emotion_analyzer.is_loaded = False  # Force rule-based
    
    def analyze(self, text: str) -> Dict:
        """
        Perform comprehensive sentiment and emotion analysis
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary with sentiment and emotion analysis results
        """
        result = {
            'text_length': len(text) if isinstance(text, str) else 0,
            'sentiment': None,
            'emotion': None,
            'emotional_manipulation_score': 0.0
        }
        
        # Sentiment analysis
        if self.sentiment_analyzer:
            result['sentiment'] = self.sentiment_analyzer.analyze(text)
        else:
            result['sentiment'] = {'polarity': 0.0, 'subjectivity': 0.0, 'sentiment_label': 'unknown'}
        
        # Emotion analysis
        if self.emotion_analyzer:
            result['emotion'] = self.emotion_analyzer.analyze(text)
        else:
            result['emotion'] = {'emotions': {}, 'dominant_emotion': 'unknown', 
                                'dominant_score': 0.0, 'emotion_intensity': 0.0}
        
        # Calculate emotional manipulation score
        result['emotional_manipulation_score'] = self._calculate_manipulation_score(result)
        
        return result
    
    def _calculate_manipulation_score(self, analysis: Dict) -> float:
        """
        Calculate a score indicating potential emotional manipulation
        
        Higher scores indicate content that may be designed to provoke
        strong emotional reactions (fear, anger) rather than inform
        """
        score = 0.0
        
        sentiment = analysis.get('sentiment', {})
        emotion = analysis.get('emotion', {})
        
        # Factor 1: Strong negative sentiment
        polarity = sentiment.get('polarity', 0)
        if polarity < -0.3:
            score += abs(polarity) * 0.3
        
        # Factor 2: High subjectivity (opinion vs fact)
        subjectivity = sentiment.get('subjectivity', 0)
        score += subjectivity * 0.2
        
        # Factor 3: High-risk emotions (anger, fear)
        emotions = emotion.get('emotions', {})
        for emo, emo_score in emotions.items():
            if emo in ['anger', 'fear', 'disgust']:
                score += emo_score * EMOTION_RISK_MULTIPLIERS.get(emo, 1.0) * 0.3
        
        # Factor 4: High emotion intensity
        intensity = emotion.get('emotion_intensity', 0)
        score += intensity * 0.2
        
        return min(score, 1.0)  # Cap at 1.0
    
    def analyze_batch(self, texts: List[str]) -> List[Dict]:
        """Analyze multiple texts"""
        return [self.analyze(text) for text in texts]
    
    def get_summary_stats(self, analyses: List[Dict]) -> Dict:
        """
        Get summary statistics from multiple analyses
        
        Args:
            analyses: List of analysis results
            
        Returns:
            Summary statistics dictionary
        """
        if not analyses:
            return {}
        
        # Extract values
        polarities = [a['sentiment']['polarity'] for a in analyses if a['sentiment']]
        subjectivities = [a['sentiment']['subjectivity'] for a in analyses if a['sentiment']]
        intensities = [a['emotion']['emotion_intensity'] for a in analyses if a['emotion']]
        manipulation_scores = [a['emotional_manipulation_score'] for a in analyses]
        
        # Count dominant emotions
        emotion_counts = {}
        for a in analyses:
            if a['emotion']:
                dom = a['emotion']['dominant_emotion']
                emotion_counts[dom] = emotion_counts.get(dom, 0) + 1
        
        return {
            'avg_polarity': np.mean(polarities) if polarities else 0,
            'avg_subjectivity': np.mean(subjectivities) if subjectivities else 0,
            'avg_emotion_intensity': np.mean(intensities) if intensities else 0,
            'avg_manipulation_score': np.mean(manipulation_scores) if manipulation_scores else 0,
            'emotion_distribution': emotion_counts,
            'total_analyzed': len(analyses)
        }


def analyze_text_emotions(text: str, use_transformers: bool = True) -> Dict:
    """
    Convenience function for quick emotion analysis
    
    Args:
        text: Text to analyze
        use_transformers: Whether to use transformer models
        
    Returns:
        Complete analysis dictionary
    """
    analyzer = SentimentEmotionAnalyzer(use_transformers=use_transformers)
    return analyzer.analyze(text)


if __name__ == "__main__":
    # Test the sentiment and emotion analysis
    test_texts = [
        "This is absolutely wonderful news! I'm so happy about this development.",
        "BREAKING: Shocking scandal exposed! You won't believe what they've been hiding!",
        "The report indicates a 2% increase in quarterly earnings, meeting analyst expectations.",
        "This is terrifying! The government is coming for your freedom! Wake up people!",
        "Scientists have discovered a new species of butterfly in the Amazon rainforest."
    ]
    
    print("Testing Sentiment and Emotion Analysis")
    print("="*60)
    
    analyzer = SentimentEmotionAnalyzer(use_transformers=False)  # Use rule-based for testing
    
    for text in test_texts:
        print(f"\nText: {text[:80]}...")
        result = analyzer.analyze(text)
        
        print(f"  Sentiment: {result['sentiment']['sentiment_label']} "
              f"(polarity: {result['sentiment']['polarity']:.2f})")
        print(f"  Dominant Emotion: {result['emotion']['dominant_emotion']} "
              f"(score: {result['emotion']['dominant_score']:.2f})")
        print(f"  Emotion Intensity: {result['emotion']['emotion_intensity']:.2f}")
        print(f"  Manipulation Score: {result['emotional_manipulation_score']:.2f}")
