"""
TruthLens Utility Functions
Helper functions and utilities for the project
"""

import re
import string
from typing import List, Dict, Optional
from collections import Counter


def extract_urls(text: str) -> List[str]:
    """Extract all URLs from text"""
    url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    return re.findall(url_pattern, text)


def count_caps_words(text: str) -> int:
    """Count words that are fully capitalized"""
    words = text.split()
    return sum(1 for word in words if word.isupper() and len(word) > 1)


def get_clickbait_score(text: str) -> float:
    """
    Calculate a clickbait score for text
    Returns value between 0 (not clickbait) and 1 (highly clickbait)
    """
    score = 0.0
    text_lower = text.lower()
    
    # Clickbait patterns
    clickbait_phrases = [
        "you won't believe",
        "shocking",
        "breaking",
        "urgent",
        "share before",
        "they don't want you to know",
        "the truth about",
        "what happened next",
        "number .* will shock you",
        "this is why",
        "here's what",
        "you need to see",
        "goes viral",
        "mind blown",
        "jaw-dropping",
        "unbelievable",
        "secret",
        "exposed",
        "revealed",
        "must see",
        "must watch"
    ]
    
    for phrase in clickbait_phrases:
        if re.search(phrase, text_lower):
            score += 0.15
    
    # Excessive punctuation
    exclamation_ratio = text.count('!') / max(len(text), 1)
    score += min(exclamation_ratio * 100, 0.2)
    
    # Excessive caps
    caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    score += min(caps_ratio * 2, 0.2)
    
    # Question marks (often used in clickbait)
    if '?' in text and any(phrase in text_lower for phrase in 
                          ['did', 'will', 'can', 'could', 'should', 'why', 'what']):
        score += 0.1
    
    return min(score, 1.0)


def get_sensationalism_indicators(text: str) -> Dict:
    """
    Analyze text for sensationalism indicators
    """
    text_lower = text.lower()
    
    # Emotional words
    fear_words = ['terrifying', 'horrifying', 'scary', 'frightening', 'alarming',
                 'dangerous', 'deadly', 'fatal', 'catastrophic', 'crisis']
    anger_words = ['outrageous', 'infuriating', 'disgusting', 'corrupt', 'evil',
                  'criminal', 'scandalous', 'shameful', 'despicable']
    urgency_words = ['urgent', 'immediately', 'now', 'breaking', 'just in',
                    'developing', 'alert', 'emergency', 'critical']
    
    indicators = {
        'fear_word_count': sum(1 for w in fear_words if w in text_lower),
        'anger_word_count': sum(1 for w in anger_words if w in text_lower),
        'urgency_word_count': sum(1 for w in urgency_words if w in text_lower),
        'caps_word_count': count_caps_words(text),
        'exclamation_count': text.count('!'),
        'clickbait_score': get_clickbait_score(text),
        'url_count': len(extract_urls(text))
    }
    
    # Overall sensationalism score
    indicators['overall_score'] = min(
        (indicators['fear_word_count'] * 0.15 +
         indicators['anger_word_count'] * 0.15 +
         indicators['urgency_word_count'] * 0.1 +
         indicators['caps_word_count'] * 0.02 +
         indicators['exclamation_count'] * 0.05 +
         indicators['clickbait_score'] * 0.3),
        1.0
    )
    
    return indicators


def get_text_statistics(text: str) -> Dict:
    """Get basic statistics about text"""
    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    return {
        'char_count': len(text),
        'word_count': len(words),
        'sentence_count': len(sentences),
        'avg_word_length': sum(len(w) for w in words) / max(len(words), 1),
        'avg_sentence_length': len(words) / max(len(sentences), 1),
        'unique_word_ratio': len(set(words)) / max(len(words), 1),
        'punctuation_ratio': sum(1 for c in text if c in string.punctuation) / max(len(text), 1)
    }


def format_risk_report(assessment) -> str:
    """Format a risk assessment as a readable report"""
    lines = [
        "=" * 60,
        "TRUTHLENS RISK ASSESSMENT REPORT",
        "=" * 60,
        "",
        f"Risk Level: {assessment.risk_level.value}",
        f"Risk Score: {assessment.risk_score:.1%}",
        "",
        "FAKE NEWS ANALYSIS",
        "-" * 40,
        f"Classification: {'FAKE' if assessment.fake_news_prediction == 1 else 'REAL'}",
        f"Confidence: {assessment.fake_news_probability:.1%}",
        "",
        "SENTIMENT ANALYSIS",
        "-" * 40,
        f"Sentiment: {assessment.sentiment_analysis.get('sentiment_label', 'N/A')}",
        f"Polarity: {assessment.sentiment_analysis.get('polarity', 0):.2f}",
        f"Subjectivity: {assessment.sentiment_analysis.get('subjectivity', 0):.2f}",
        "",
        "EMOTION ANALYSIS",
        "-" * 40,
        f"Dominant Emotion: {assessment.emotion_analysis.get('dominant_emotion', 'N/A')}",
        f"Emotion Intensity: {assessment.emotion_analysis.get('emotion_intensity', 0):.2f}",
        "",
        "RISK FACTORS",
        "-" * 40,
    ]
    
    for factor, value in assessment.risk_factors.items():
        if isinstance(value, float):
            lines.append(f"  {factor}: {value:.4f}")
        else:
            lines.append(f"  {factor}: {value}")
    
    lines.extend([
        "",
        "RECOMMENDATIONS",
        "-" * 40,
    ])
    
    for rec in assessment.recommendations:
        lines.append(f"  • {rec}")
    
    lines.extend([
        "",
        "=" * 60,
    ])
    
    return "\n".join(lines)


def batch_analyze_texts(texts: List[str], engine) -> List[Dict]:
    """
    Analyze multiple texts and return summary statistics
    """
    assessments = engine.analyze_batch(texts)
    
    results = []
    for assessment in assessments:
        results.append({
            'risk_score': assessment.risk_score,
            'risk_level': assessment.risk_level.value,
            'fake_probability': assessment.fake_news_probability,
            'sentiment': assessment.sentiment_analysis.get('sentiment_label'),
            'dominant_emotion': assessment.emotion_analysis.get('dominant_emotion'),
            'emotion_intensity': assessment.emotion_analysis.get('emotion_intensity', 0)
        })
    
    return results


if __name__ == "__main__":
    # Test utilities
    test_text = """
    BREAKING NEWS! You won't BELIEVE what the government is HIDING from you!
    Scientists are TERRIFIED and the media won't report this! Share immediately
    before they DELETE this post! The TRUTH will SHOCK you!
    """
    
    print("Testing utility functions...")
    print("\nText Statistics:")
    stats = get_text_statistics(test_text)
    for k, v in stats.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
    
    print("\nSensationalism Indicators:")
    indicators = get_sensationalism_indicators(test_text)
    for k, v in indicators.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
    
    print(f"\nClickbait Score: {get_clickbait_score(test_text):.2f}")
