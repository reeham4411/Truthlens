"""
TruthLens Data Preprocessing Module
Handles data loading, cleaning, and preparation for model training
"""

import pandas as pd
import numpy as np
import re
import string
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')

# Try importing optional NLP libraries
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

from config import DATASET_FILE, MIN_TEXT_LENGTH, BINARY_LABEL_MAPPING, RATING_CATEGORIES


class TextPreprocessor:
    """Handles text cleaning and preprocessing"""
    
    def __init__(self, remove_stopwords: bool = False, lemmatize: bool = False):
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        
        if NLTK_AVAILABLE and (remove_stopwords or lemmatize):
            self._download_nltk_resources()
            if remove_stopwords:
                self.stop_words = set(stopwords.words('english'))
            if lemmatize:
                self.lemmatizer = WordNetLemmatizer()
    
    def _download_nltk_resources(self):
        """Download required NLTK resources"""
        resources = ['punkt', 'stopwords', 'wordnet', 'punkt_tab']
        for resource in resources:
            try:
                nltk.download(resource, quiet=True)
            except:
                pass
    
    def clean_text(self, text: str) -> str:
        """Clean and preprocess text"""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove special characters and numbers (keep basic punctuation for sentiment)
        text = re.sub(r'[^a-zA-Z\s.,!?]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Optional: Remove stopwords
        if self.remove_stopwords and NLTK_AVAILABLE:
            try:
                words = word_tokenize(text)
                words = [w for w in words if w not in self.stop_words]
                text = ' '.join(words)
            except:
                pass
        
        # Optional: Lemmatization
        if self.lemmatize and NLTK_AVAILABLE:
            try:
                words = word_tokenize(text)
                words = [self.lemmatizer.lemmatize(w) for w in words]
                text = ' '.join(words)
            except:
                pass
        
        return text
    
    def extract_features(self, text: str) -> dict:
        """Extract linguistic features from text"""
        if not isinstance(text, str):
            return self._empty_features()
        
        features = {
            'char_count': len(text),
            'word_count': len(text.split()),
            'sentence_count': text.count('.') + text.count('!') + text.count('?'),
            'exclamation_count': text.count('!'),
            'question_count': text.count('?'),
            'caps_ratio': sum(1 for c in text if c.isupper()) / max(len(text), 1),
            'avg_word_length': np.mean([len(w) for w in text.split()]) if text.split() else 0,
        }
        
        # Sensationalism indicators
        sensational_words = ['breaking', 'shocking', 'unbelievable', 'urgent', 
                           'exclusive', 'secret', 'bombshell', 'exposed', 'scandal']
        features['sensational_word_count'] = sum(1 for word in sensational_words if word in text.lower())
        
        return features
    
    def _empty_features(self) -> dict:
        """Return empty feature dictionary"""
        return {
            'char_count': 0,
            'word_count': 0,
            'sentence_count': 0,
            'exclamation_count': 0,
            'question_count': 0,
            'caps_ratio': 0,
            'avg_word_length': 0,
            'sensational_word_count': 0,
        }


class DataLoader:
    """Handles loading and preparing the Pakistani dataset"""
    
    def __init__(self, dataset_path: str = DATASET_FILE):
        self.dataset_path = dataset_path
        self.preprocessor = TextPreprocessor()
    
    def load_data(self) -> pd.DataFrame:
        """Load the Pakistani consolidated dataset"""
        print("Loading Pakistani dataset...")
        
        # Read CSV with proper handling
        try:
            df = pd.read_csv(self.dataset_path, 
                            encoding='utf-8', 
                            on_bad_lines='skip',
                            engine='python')
        except:
            df = pd.read_csv(self.dataset_path, 
                            encoding='latin-1', 
                            on_bad_lines='skip',
                            engine='python')
        
        print(f"Total samples loaded: {len(df)}")
        
        return df
    
    def prepare_dataset(self, sample_size: Optional[int] = None) -> pd.DataFrame:
        """Prepare dataset for training"""
        df = self.load_data()
        
        # Identify text column (could be 'Text', 'Title', or 'Content')
        text_cols = ['Text', 'Title', 'Content']
        available_text_cols = [col for col in text_cols if col in df.columns]
        
        if not available_text_cols:
            raise ValueError(f"No text column found. Available columns: {df.columns.tolist()}")
        
        # Combine available text columns
        df['combined_text'] = ''
        for col in available_text_cols:
            df['combined_text'] = df['combined_text'] + ' ' + df[col].fillna('')
        
        # Get the rating column
        rating_col = 'Textual Rating'
        if rating_col not in df.columns:
            raise ValueError(f"Rating column '{rating_col}' not found")
        
        # Clean and normalize ratings
        df['rating_clean'] = df[rating_col].fillna('').str.lower().str.strip()
        
        # Show rating distribution before filtering
        print(f"\nOriginal rating distribution:")
        print(df['rating_clean'].value_counts().head(15))
        
        # Map to binary labels
        df['label'] = df['rating_clean'].map(BINARY_LABEL_MAPPING)
        
        # Keep only rows with valid labels
        df = df.dropna(subset=['label'])
        df['label'] = df['label'].astype(int)
        
        # Also store the risk score for multi-class use
        df['risk_score'] = df['rating_clean'].map(RATING_CATEGORIES).fillna(0.5)
        
        print(f"\nAfter label mapping: {len(df)} samples")
        print(f"Label distribution:")
        print(df['label'].value_counts())
        
        # Sample if specified
        if sample_size and sample_size < len(df):
            df = df.sample(n=sample_size, random_state=42)
            print(f"Sampled to {sample_size} samples")
        
        # Clean text
        print("\nCleaning text data...")
        df['cleaned_text'] = df['combined_text'].apply(self.preprocessor.clean_text)
        
        # Filter out very short texts
        df = df[df['cleaned_text'].str.split().str.len() >= MIN_TEXT_LENGTH]
        
        # Extract features
        print("Extracting features...")
        features_df = df['combined_text'].apply(
            lambda x: pd.Series(self.preprocessor.extract_features(x))
        )
        df = pd.concat([df, features_df], axis=1)
        
        # Keep relevant columns
        df = df[['combined_text', 'cleaned_text', 'label', 'risk_score', 'rating_clean',
                 'char_count', 'word_count', 'sentence_count', 'exclamation_count',
                 'question_count', 'caps_ratio', 'avg_word_length', 'sensational_word_count']].copy()
        
        # Shuffle dataset
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"\nFinal dataset size: {len(df)}")
        print(f"Label distribution:\n{df['label'].value_counts()}")
        
        return df
    
    def get_train_test_split(self, df: pd.DataFrame, test_size: float = 0.2) -> Tuple:
        """Split data into training and testing sets"""
        from sklearn.model_selection import train_test_split
        
        X = df['cleaned_text'].values
        y = df['label'].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        
        return X_train, X_test, y_train, y_test


def prepare_data_for_training(sample_size: Optional[int] = None) -> Tuple:
    """Main function to prepare data for model training"""
    loader = DataLoader()
    df = loader.prepare_dataset(sample_size=sample_size)
    X_train, X_test, y_train, y_test = loader.get_train_test_split(df)
    
    return df, X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Test the preprocessing module
    df, X_train, X_test, y_train, y_test = prepare_data_for_training(sample_size=1000)
    print("\nSample cleaned text:")
    print(df['cleaned_text'].iloc[0][:500])
