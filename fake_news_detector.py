"""
TruthLens Fake News Detection Model
Implements multiple classifiers for fake news detection
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional, List
import joblib
import os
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

from config import MODELS_DIR, MODEL_CONFIG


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
        
        models = {
            'logistic': LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=MODEL_CONFIG['random_state'],
                class_weight='balanced',
                n_jobs=-1
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                random_state=MODEL_CONFIG['random_state'],
                class_weight='balanced',
                n_jobs=-1
            ),
            'naive_bayes': MultinomialNB(alpha=0.1),
            'svm': CalibratedClassifierCV(
                LinearSVC(
                    C=1.0,
                    max_iter=2000,
                    random_state=MODEL_CONFIG['random_state'],
                    class_weight='balanced'
                ),
                cv=3
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=MODEL_CONFIG['random_state']
            )
        }
        
        if self.model_type == 'ensemble':
            # Create ensemble of multiple models
            return VotingClassifier(
                estimators=[
                    ('lr', models['logistic']),
                    ('rf', models['random_forest']),
                    ('nb', models['naive_bayes']),
                ],
                voting='soft',  # Use probability-based voting
                n_jobs=-1
            )
        
        return models.get(self.model_type, models['logistic'])
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict:
        """
        Train the fake news detection model
        
        Args:
            X_train: Training text data
            y_train: Training labels
            
        Returns:
            Dictionary with training metrics
        """
        print(f"Training {self.model_type} model...")
        
        # Create and fit vectorizer
        self.vectorizer = self._create_vectorizer()
        X_train_vectorized = self.vectorizer.fit_transform(X_train)
        self.feature_names = self.vectorizer.get_feature_names_out()
        
        print(f"Vocabulary size: {len(self.feature_names)}")
        print(f"Feature matrix shape: {X_train_vectorized.shape}")
        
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
        
        # Get predictions and probabilities
        predictions = self.model.predict(X_vectorized)
        probabilities = self.model.predict_proba(X_vectorized)[:, 1]
        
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
