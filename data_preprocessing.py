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

from config import FAKE_NEWS_FILE, REAL_NEWS_FILE, MIN_TEXT_LENGTH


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
    """Handles loading and preparing the dataset"""
    
    def __init__(self, fake_news_path: str = FAKE_NEWS_FILE, 
                 real_news_path: str = REAL_NEWS_FILE):
        self.fake_news_path = fake_news_path
        self.real_news_path = real_news_path
        self.preprocessor = TextPreprocessor()
    
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load fake and real news datasets"""
        print("Loading datasets...")
        
        # Read CSV with proper handling for multi-line text fields
        try:
            fake_df = pd.read_csv(self.fake_news_path, 
                                  encoding='utf-8', 
                                  on_bad_lines='skip',
                                  engine='python')
        except:
            fake_df = pd.read_csv(self.fake_news_path, 
                                  encoding='latin-1', 
                                  on_bad_lines='skip',
                                  engine='python')
        
        try:
            real_df = pd.read_csv(self.real_news_path,
                                  encoding='utf-8',
                                  on_bad_lines='skip', 
                                  engine='python')
        except:
            real_df = pd.read_csv(self.real_news_path,
                                  encoding='latin-1',
                                  on_bad_lines='skip',
                                  engine='python')
        
        print(f"Fake news samples: {len(fake_df)}")
        print(f"Real news samples: {len(real_df)}")
        
        return fake_df, real_df
    
    def prepare_dataset(self, sample_size: Optional[int] = None) -> pd.DataFrame:
        """Prepare combined dataset for training"""
        fake_df, real_df = self.load_data()
        
        # Add labels
        fake_df['label'] = 1  # 1 = Fake
        real_df['label'] = 0  # 0 = Real
        
        # Combine datasets
        df = pd.concat([fake_df, real_df], ignore_index=True)
        
        # Sample if specified (for faster development/testing)
        if sample_size and sample_size < len(df):
            df = df.sample(n=sample_size, random_state=42)
        
        # Select relevant columns
        df = df[['id', 'title', 'text', 'label']].copy()
        
        # Combine title and text for analysis
        df['combined_text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
        
        # Clean text
        print("Cleaning text data...")
        df['cleaned_text'] = df['combined_text'].apply(self.preprocessor.clean_text)
        
        # Filter out very short texts
        df = df[df['cleaned_text'].str.split().str.len() >= MIN_TEXT_LENGTH]
        
        # Extract features
        print("Extracting features...")
        features_df = df['combined_text'].apply(
            lambda x: pd.Series(self.preprocessor.extract_features(x))
        )
        df = pd.concat([df, features_df], axis=1)
        
        # Shuffle dataset
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"Final dataset size: {len(df)}")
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
