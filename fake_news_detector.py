"""
TruthLens Fake News Detection Model
Implements multiple classifiers for fake news detection
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional, List
import joblib
import os
import re
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV

# Optional import for SMOTE (only needed during training)
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.pipeline import Pipeline as ImbPipeline
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("Warning: imbalanced-learn not installed. SMOTE will not be available.")

from config import MODELS_DIR, MODEL_CONFIG

# Threshold for fake news classification
FAKE_NEWS_THRESHOLD = 0.42  # Slightly lower to catch more fake news


def detect_absurd_claims(text: str) -> dict:
    """
    Detect absurd/satirical fake news by checking for unlikely combinations
    and extreme/impossible claims
    """
    if not isinstance(text, str):
        return {'score': 0.0, 'reason': ''}
    
    text_lower = text.lower()
    score = 0.0
    reasons = []
    
    # ============================================
    # 1. EXTREME GOVERNMENT/COUNTRY CLAIMS
    # ============================================
    # These are impossible or highly exaggerated claims about countries/governments
    
    extreme_actions = [
        # Internet/communication bans
        (r'(completely|entirely|totally|fully)\s+(banned?|block|shut\s*(down)?|cut\s*off).*?(internet|wifi|mobile|phones?|communication)', 0.85, 'Extreme: Complete internet/communication ban'),
        (r'(banned?|block|shut\s*down).*?(internet|wifi|mobile).*?(nationwide|entire\s*country|whole\s*country|all\s*of)', 0.85, 'Extreme: Nationwide internet ban'),
        (r'(internet|wifi|mobile).*?(banned?|block|shut).*?(month|year|forever|permanently|indefinitely)', 0.85, 'Extreme: Long-term internet ban'),
        
        # Complete bans on common things
        (r'(completely|entirely|totally)\s+(banned?|prohibit|outlaw).*?(all\s*)?(cars?|vehicles?|driving)', 0.8, 'Extreme: Complete vehicle ban'),
        (r'(banned?|prohibit).*?(all\s*)?(schools?|education|universities?|colleges?).*?(nationwide|entire|whole)', 0.8, 'Extreme: Education ban'),
        (r'(completely|entirely)\s+(banned?|prohibit).*?(women|men|children).*?from', 0.75, 'Extreme: Demographic ban'),
        
        # Impossible economic claims
        (r'(pakistan|india|country).*?(declared?\s*)?(bankruptcy|bankrupt|insolvent)', 0.7, 'Extreme: Country bankruptcy claim'),
        (r'(gives?\s*away|distribut|free).*?(billion|million|crore).*?(every|all)\s*(citizen|person|people)', 0.85, 'Extreme: Unrealistic money distribution'),
        
        # War/conflict exaggerations
        (r'(declared?\s*war|attack|invade|bomb).*?(today|yesterday|just\s*now)', 0.7, 'Extreme: Sudden war declaration'),
        (r'(nuclear|atomic)\s*(bomb|attack|strike|war)', 0.8, 'Extreme: Nuclear threat claim'),
        
        # Death/disaster exaggerations  
        (r'(million|thousand)s?\s*(dead|killed|die|death).*?(today|overnight|hours?)', 0.85, 'Extreme: Mass casualty claim'),
        (r'(entire|whole)\s*(city|country|province).*?(destroyed|wiped|gone|vanished)', 0.8, 'Extreme: Complete destruction claim'),
        
        # Government collapse claims
        (r'(government|parliament|assembly).*?(collapsed?|dissolved?|resigned?\s*en\s*masse)', 0.6, 'Potential: Government collapse claim'),
        (r'(martial\s*law|emergency|curfew).*?(declared|imposed).*?(nationwide|entire|whole)', 0.6, 'Potential: Nationwide emergency'),
    ]
    
    for pattern, pattern_score, reason in extreme_actions:
        if re.search(pattern, text_lower):
            if pattern_score > score:
                score = pattern_score
                reasons.append(reason)
    
    # Check for "completely/entirely/totally" + extreme action keywords
    if re.search(r'(completely|entirely|totally|fully)', text_lower):
        extreme_keywords = ['banned', 'shut down', 'blocked', 'prohibited', 'outlawed', 'closed']
        for keyword in extreme_keywords:
            if keyword in text_lower:
                nationwide_words = ['nationwide', 'entire country', 'whole country', 'all of pakistan', 'all of india', 'entire nation']
                for nw in nationwide_words:
                    if nw in text_lower:
                        score = max(score, 0.85)
                        if 'Extreme nationwide ban' not in str(reasons):
                            reasons.append('Extreme nationwide ban detected')
                        break
    
    # ============================================
    # 2. HIGH-PROFILE POLITICAL FIGURES + MUNDANE
    # ============================================
    political_figures = [
        'prime minister', 'pm ', 'president', 'minister', 'chief minister',
        'governor', 'general', 'army chief', 'coas', 'cjp', 'chief justice',
        'nawaz sharif', 'imran khan', 'shehbaz sharif', 'bilawal', 'zardari',
        'khawaja asif', 'shah mahmood', 'fawad chaudhry', 'maryam nawaz',
        'defence minister', 'foreign minister', 'finance minister'
    ]
    
    mundane_activities = [
        'pizza', 'burger', 'restaurant', 'inaugurates shop', 'opens store',
        'kfc', 'mcdonalds', 'pizza hut', 'dominos', 'food chain',
        'salon', 'barber', 'gym', 'dance', 'singing', 'tiktok',
        'wedding', 'party', 'disco', 'club', 'bar'
    ]
    
    has_political_figure = False
    for figure in political_figures:
        if figure in text_lower:
            has_political_figure = True
            break
    
    if has_political_figure:
        for activity in mundane_activities:
            if activity in text_lower:
                score = max(score, 0.8)
                reasons.append(f"Absurd: Political figure + '{activity}'")
                break
    
    # ============================================
    # 3. SATIRICAL PATTERNS
    # ============================================
    satirical_patterns = [
        (r'(minister|pm|president).*?(pizza|burger|kfc|restaurant|shop)', 0.7, 'Political figure doing mundane activity'),
        (r'(inaugurate|launch|open).*?(pizza|burger|restaurant|shop|store)', 0.5, 'Important person at mundane event'),
        (r'(army|general|military).*?(dance|tiktok|singing|party)', 0.8, 'Military + entertainment'),
    ]
    
    for pattern, pattern_score, reason in satirical_patterns:
        if re.search(pattern, text_lower):
            if pattern_score > score:
                score = pattern_score
                if reason not in reasons:
                    reasons.append(reason)
    
    # ============================================
    # 4. TIME-BASED EXAGGERATIONS
    # ============================================
    # Claims about very long durations are often fake
    time_exaggerations = [
        (r'for\s*(an?\s*)?(entire|whole)\s*(month|year)', 0.7, 'Extreme time duration claim'),
        (r'(forever|permanently|indefinitely|eternally)', 0.6, 'Permanent action claim'),
        (r'(never|no\s*one\s*ever|first\s*time\s*in\s*history)', 0.5, 'Historical superlative claim'),
    ]
    
    for pattern, pattern_score, reason in time_exaggerations:
        if re.search(pattern, text_lower):
            if pattern_score > score:
                score = pattern_score
                if reason not in reasons:
                    reasons.append(reason)
    
    # ============================================
    # 5. SHORT HEADLINE CHECK
    # ============================================
    if len(text.split()) < 15 and score >= 0.5:
        # Short texts with suspicious patterns are more likely fake
        score = min(score + 0.1, 0.95)
        if "Short suspicious headline" not in reasons:
            reasons.append("Short suspicious headline")
    
    return {'score': score, 'reasons': reasons}


def detect_fake_news_patterns(text: str) -> dict:
    """Simple helper - returns minimal score, let the model do the work"""
    return {'score': 0.0, 'patterns': [], 'category': 'none', 'category_scores': {}}


def get_scam_score(text: str) -> float:
    """
    Wrapper function for backwards compatibility
    Returns just the score from pattern detection
    """
    result = detect_fake_news_patterns(text)
    return result['score']


class FakeNewsDetector:
    """
    Fake News Detection Model using traditional ML approaches
    Supports multiple classifiers with ensemble voting
    """
    
    def __init__(self, model_type: str = "ensemble"):
        """
        Initialize the detector
        
        Args:
            model_type: 'logistic', 'random_forest', 'naive_bayes', 'svm', 'gradient_boosting', 'ensemble'
        """
        self.model_type = model_type
        self.vectorizer = None
        self.model = None
        self.is_trained = False
        self.feature_names = None
        
    def _create_vectorizer(self) -> TfidfVectorizer:
        """Create TF-IDF vectorizer with optimized parameters"""
        return TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 3),  # Unigrams, bigrams, and trigrams
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents='unicode',
            analyzer='word',
            token_pattern=r'\w{2,}',  # Words with 2+ characters
            stop_words='english'
        )
    
    def _create_model(self):
        """Create the classification model based on model_type"""
        
        # Use VERY aggressive class weights to penalize missing fake news
        custom_weights = {0: 1, 1: 5}  # 5x penalty for misclassifying fake as real
        
        models = {
            'logistic': LogisticRegression(
                C=0.5,  # More regularization
                max_iter=1000,
                random_state=MODEL_CONFIG['random_state'],
                class_weight=custom_weights,
                n_jobs=-1
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=300,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=MODEL_CONFIG['random_state'],
                class_weight=custom_weights,
                n_jobs=-1
            ),
            'naive_bayes': MultinomialNB(alpha=0.1),
            'svm': CalibratedClassifierCV(
                LinearSVC(
                    C=0.5,
                    max_iter=2000,
                    random_state=MODEL_CONFIG['random_state'],
                    class_weight=custom_weights
                ),
                cv=3
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.1,
                random_state=MODEL_CONFIG['random_state']
            )
        }
        
        if self.model_type == 'ensemble':
            # Create ensemble with all models for better coverage
            return VotingClassifier(
                estimators=[
                    ('lr', models['logistic']),
                    ('rf', models['random_forest']),
                    ('nb', models['naive_bayes']),
                    ('svm', models['svm']),
                ],
                voting='soft',
                weights=[2, 2, 1, 1],  # Weight LR and RF higher
                n_jobs=-1
            )
        
        return models.get(self.model_type, models['logistic'])
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, use_smote: bool = True) -> Dict:
        """
        Train the fake news detection model with class imbalance handling
        
        Args:
            X_train: Training text data
            y_train: Training labels
            use_smote: Whether to use SMOTE for oversampling minority class
            
        Returns:
            Dictionary with training metrics
        """
        print(f"Training {self.model_type} model...")
        
        # Check class distribution
        unique, counts = np.unique(y_train, return_counts=True)
        class_dist = dict(zip(unique, counts))
        print(f"Original class distribution: {class_dist}")
        
        # Create and fit vectorizer
        self.vectorizer = self._create_vectorizer()
        X_train_vectorized = self.vectorizer.fit_transform(X_train)
        self.feature_names = self.vectorizer.get_feature_names_out()
        
        print(f"Vocabulary size: {len(self.feature_names)}")
        print(f"Feature matrix shape: {X_train_vectorized.shape}")
        
        # Apply SMOTE for oversampling if enabled and there's class imbalance
        if use_smote and SMOTE_AVAILABLE and len(class_dist) == 2:
            minority_class = min(class_dist, key=class_dist.get)
            majority_class = max(class_dist, key=class_dist.get)
            
            if class_dist[minority_class] < class_dist[majority_class] * 0.9:
                print("\nApplying AGGRESSIVE SMOTE to fully balance classes...")
                try:
                    # Use SMOTE to oversample minority class to 100% of majority
                    smote = SMOTE(
                        sampling_strategy=1.0,  # Make classes EQUAL
                        random_state=MODEL_CONFIG['random_state'],
                        k_neighbors=5
                    )
                    X_train_resampled, y_train_resampled = smote.fit_resample(
                        X_train_vectorized, y_train
                    )
                    
                    # Update distribution info
                    unique_new, counts_new = np.unique(y_train_resampled, return_counts=True)
                    new_dist = dict(zip(unique_new, counts_new))
                    print(f"Resampled class distribution: {new_dist}")
                    
                    X_train_vectorized = X_train_resampled
                    y_train = y_train_resampled
                except Exception as e:
                    print(f"SMOTE failed, using original data: {e}")
        
        # Create and train model
        self.model = self._create_model()
        self.model.fit(X_train_vectorized, y_train)
        
        # Get training predictions
        y_train_pred = self.model.predict(X_train_vectorized)
        y_train_proba = self.model.predict_proba(X_train_vectorized)[:, 1]
        
        self.is_trained = True
        
        # Calculate training metrics
        metrics = {
            'accuracy': accuracy_score(y_train, y_train_pred),
            'precision': precision_score(y_train, y_train_pred),
            'recall': recall_score(y_train, y_train_pred),
            'f1': f1_score(y_train, y_train_pred),
            'roc_auc': roc_auc_score(y_train, y_train_proba)
        }
        
        print(f"Training Accuracy: {metrics['accuracy']:.4f}")
        print(f"Training F1 Score: {metrics['f1']:.4f}")
        
        return metrics
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evaluate the model on test data
        
        Args:
            X_test: Test text data
            y_test: Test labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        print("Evaluating model...")
        
        # Transform test data
        X_test_vectorized = self.vectorizer.transform(X_test)
        
        # Get predictions
        y_pred = self.model.predict(X_test_vectorized)
        y_proba = self.model.predict_proba(X_test_vectorized)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, 
                                                          target_names=['Real', 'Fake'])
        }
        
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1 Score:  {metrics['f1']:.4f}")
        print(f"ROC AUC:   {metrics['roc_auc']:.4f}")
        print("\nClassification Report:")
        print(metrics['classification_report'])
        
        return metrics
    
    def predict(self, texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict whether texts are fake or real
        
        Args:
            texts: List of text strings to classify
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Handle single text input
        if isinstance(texts, str):
            texts = [texts]
        
        # Transform texts
        X_vectorized = self.vectorizer.transform(texts)
        
        # Get probabilities from model
        base_probabilities = self.model.predict_proba(X_vectorized)[:, 1]
        
        # Apply absurd claim detection
        final_probabilities = []
        for i, text in enumerate(texts):
            base_prob = base_probabilities[i]
            
            # Check for absurd/satirical claims
            absurd_check = detect_absurd_claims(text)
            absurd_score = absurd_check['score']
            
            if absurd_score > 0.5:
                # High absurdity detected - override with absurd score
                final_prob = max(base_prob, absurd_score)
            elif absurd_score > 0.3:
                # Moderate absurdity - blend
                final_prob = base_prob * 0.4 + absurd_score * 0.6
            else:
                # No absurdity - use model
                final_prob = base_prob
            
            final_probabilities.append(final_prob)
        
        probabilities = np.array(final_probabilities)
        predictions = (probabilities > FAKE_NEWS_THRESHOLD).astype(int)
        
        return predictions, probabilities
    
    def get_important_features(self, top_n: int = 20) -> Dict[str, List]:
        """
        Get the most important features for classification
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            Dictionary with fake and real news indicators
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        # Get feature importances (works best with logistic regression)
        if hasattr(self.model, 'coef_'):
            coef = self.model.coef_[0]
        elif hasattr(self.model, 'feature_importances_'):
            coef = self.model.feature_importances_
        else:
            # For ensemble, use logistic regression coefficients if available
            try:
                coef = self.model.named_estimators_['lr'].coef_[0]
            except:
                return {'fake_indicators': [], 'real_indicators': []}
        
        # Get top features for fake news (positive coefficients)
        fake_indices = np.argsort(coef)[-top_n:][::-1]
        fake_features = [(self.feature_names[i], coef[i]) for i in fake_indices]
        
        # Get top features for real news (negative coefficients)
        real_indices = np.argsort(coef)[:top_n]
        real_features = [(self.feature_names[i], coef[i]) for i in real_indices]
        
        return {
            'fake_indicators': fake_features,
            'real_indicators': real_features
        }
    
    def save_model(self, filename: str = "fake_news_detector.joblib"):
        """Save the trained model to disk"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        filepath = os.path.join(MODELS_DIR, filename)
        
        model_data = {
            'model': self.model,
            'vectorizer': self.vectorizer,
            'model_type': self.model_type,
            'feature_names': self.feature_names
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filename: str = "fake_news_detector.joblib"):
        """Load a trained model from disk"""
        filepath = os.path.join(MODELS_DIR, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.vectorizer = model_data['vectorizer']
        self.model_type = model_data['model_type']
        self.feature_names = model_data['feature_names']
        self.is_trained = True
        
        print(f"Model loaded from {filepath}")


class TransformerFakeNewsDetector:
    """
    Fake News Detection using Transformer models (BERT-based)
    For better accuracy with GPU support
    """
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or MODEL_CONFIG['transformer_model']
        self.model = None
        self.tokenizer = None
        self.device = None
        self.is_trained = False
        
    def _setup_device(self):
        """Setup computation device (GPU if available)"""
        try:
            import torch
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            print(f"Using device: {self.device}")
        except ImportError:
            print("PyTorch not available. Using CPU.")
            self.device = 'cpu'
    
    def _load_pretrained(self):
        """Load pretrained transformer model"""
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            
            print(f"Loading {self.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, 
                num_labels=2
            )
            self.model.to(self.device)
            print("Model loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading transformer model: {e}")
            return False
    
    def predict(self, texts: List[str], batch_size: int = 8) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict using transformer model
        
        Note: This is a basic implementation. For full training,
        use the train.py script with proper fine-tuning.
        """
        if self.model is None:
            self._setup_device()
            if not self._load_pretrained():
                raise RuntimeError("Could not load transformer model")
        
        import torch
        
        if isinstance(texts, str):
            texts = [texts]
        
        all_predictions = []
        all_probabilities = []
        
        self.model.eval()
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                
                # Tokenize
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=MODEL_CONFIG.get('max_length', 512),
                    return_tensors='pt'
                ).to(self.device)
                
                # Get predictions
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                
                all_predictions.extend(preds.cpu().numpy())
                all_probabilities.extend(probs[:, 1].cpu().numpy())
        
        return np.array(all_predictions), np.array(all_probabilities)


def train_and_evaluate_models(X_train: np.ndarray, X_test: np.ndarray,
                              y_train: np.ndarray, y_test: np.ndarray) -> Dict:
    """
    Train and compare multiple models
    
    Returns:
        Dictionary with results for each model type
    """
    model_types = ['logistic', 'random_forest', 'naive_bayes', 'ensemble']
    results = {}
    
    for model_type in model_types:
        print(f"\n{'='*50}")
        print(f"Training {model_type.upper()} model")
        print('='*50)
        
        detector = FakeNewsDetector(model_type=model_type)
        train_metrics = detector.train(X_train, y_train)
        eval_metrics = detector.evaluate(X_test, y_test)
        
        results[model_type] = {
            'train_metrics': train_metrics,
            'eval_metrics': eval_metrics,
            'model': detector
        }
    
    # Find best model
    best_model = max(results.keys(), key=lambda k: results[k]['eval_metrics']['f1'])
    print(f"\n{'='*50}")
    print(f"BEST MODEL: {best_model.upper()} (F1: {results[best_model]['eval_metrics']['f1']:.4f})")
    print('='*50)
    
    return results


if __name__ == "__main__":
    # Test the fake news detector
    from data_preprocessing import prepare_data_for_training
    
    print("Preparing data...")
    df, X_train, X_test, y_train, y_test = prepare_data_for_training(sample_size=2000)
    
    print("\nTraining ensemble model...")
    detector = FakeNewsDetector(model_type='ensemble')
    detector.train(X_train, y_train)
    detector.evaluate(X_test, y_test)
    
    # Test prediction
    test_text = "BREAKING: Scientists discover shocking truth about vaccines!"
    pred, prob = detector.predict(test_text)
    print(f"\nTest prediction for: '{test_text}'")
    print(f"Prediction: {'FAKE' if pred[0] == 1 else 'REAL'} (probability: {prob[0]:.4f})")
    
    # Save model
    detector.save_model()
