"""Test scam detection"""
from risk_scorer import detect_scam_indicators, RiskScorer
from fake_news_detector import FakeNewsDetector, get_scam_score, detect_fake_news_patterns
from sentiment_analyzer import SentimentEmotionAnalyzer

# Test multiple examples
test_cases = [
    # FAKE NEWS EXAMPLES
    ("FAKE - Quantum AI Scam", """The Parliament of Pakistan has been obliged to pay Rs60 lakh to every individual who starts investing in the state-backed artificial intelligence platform called Quantum AI, beginning with as little as Rs70,000."""),
    
    ("FAKE - Investment Scam", """BREAKING: Government announces free money scheme! Every citizen can earn Rs 5 lakh per month by investing just Rs 10,000. Guaranteed 100% returns! Act now, limited time offer!"""),
    
    ("FAKE - Health Misinformation", """SHOCKING: Scientists discover that 5G towers cause coronavirus! The government doesn't want you to know this secret. Share before they delete this!"""),
    
    ("FAKE - Clickbait", """You won't BELIEVE what this politician said! The truth will SHOCK you! Must watch before it's deleted!!!"""),
    
    ("FAKE - Political Fake News", """in Pakistan has become an increasing issue in the 21st century, especially within the realm of social media. The President of Pakistan, Arif Alvi, has penned an editorial for The News specifically condemning the plague of falsehoods that permeate the media and how it "created a deep sense of surprise and resentment in a population suffering from inflation and poverty"."""),
    
    # REAL NEWS EXAMPLES  
    ("REAL - Normal News", """The State Bank of Pakistan announced a 0.5% increase in interest rates following the monetary policy committee meeting held on Tuesday in Islamabad."""),
    
    ("REAL - Sports News", """Pakistan cricket team won the match against India by 5 wickets in the Asia Cup 2024. Captain Babar Azam scored 78 runs."""),
    
    ("REAL - Weather Report", """The Pakistan Meteorological Department has forecast heavy rainfall in Lahore and surrounding areas over the next three days."""),
]

print('='*70)
print('TRUTHLENS FAKE NEWS DETECTION TEST')
print('='*70)

# Load model
detector = FakeNewsDetector()
detector.load_model()
analyzer = SentimentEmotionAnalyzer()
risk_scorer = RiskScorer(detector, analyzer)

print("\nModel loaded successfully!\n")

for label, text in test_cases:
    print('-'*70)
    print(f'TEST: {label}')
    print(f'Text: {text[:80]}...')
    print()
    
    # Get pattern analysis
    patterns = detect_fake_news_patterns(text)
    print(f'Pattern Score: {patterns["score"]:.2f}')
    print(f'Category: {patterns["category"]}')
    if patterns['patterns']:
        print(f'Detected Patterns: {", ".join(patterns["patterns"][:5])}')
    
    # Get full assessment
    assessment = risk_scorer.assess(text)
    
    print()
    print(f'>>> PREDICTION: {"🚨 FAKE" if assessment.fake_news_prediction == 1 else "✅ REAL"}')
    print(f'>>> Fake Probability: {assessment.fake_news_probability:.2%}')
    print(f'>>> Risk Level: {assessment.risk_level.value}')
    print()

print('='*70)
print('TEST COMPLETE')
print('='*70)
