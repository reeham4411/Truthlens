"""
TruthLens Training Script
Main script to train all models and generate evaluation reports
"""

import os
import sys
import time
import argparse
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import MODELS_DIR, OUTPUTS_DIR, MODEL_CONFIG
from data_preprocessing import DataLoader, prepare_data_for_training
from fake_news_detector import FakeNewsDetector, train_and_evaluate_models
from sentiment_analyzer import SentimentEmotionAnalyzer
from risk_scorer import RiskScorer, TruthLensEngine


def print_banner():
    """Print TruthLens banner"""
    banner = """
    ╔═══════════════════════════════════════════════════════════════════╗
    ║                                                                   ║
    ║   ████████╗██████╗ ██╗   ██╗████████╗██╗  ██╗██╗     ███████╗   ║
    ║   ╚══██╔══╝██╔══██╗██║   ██║╚══██╔══╝██║  ██║██║     ██╔════╝   ║
    ║      ██║   ██████╔╝██║   ██║   ██║   ███████║██║     █████╗     ║
    ║      ██║   ██╔══██╗██║   ██║   ██║   ██╔══██║██║     ██╔══╝     ║
    ║      ██║   ██║  ██║╚██████╔╝   ██║   ██║  ██║███████╗███████╗   ║
    ║      ╚═╝   ╚═╝  ╚═╝ ╚═════╝    ╚═╝   ╚═╝  ╚═╝╚══════╝╚══════╝   ║
    ║                                                                   ║
    ║         AI-Based Fake News Detection with Sentiment Analysis      ║
    ║                                                                   ║
    ╚═══════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def create_visualizations(df: pd.DataFrame, y_test: np.ndarray, 
                         y_pred: np.ndarray, y_proba: np.ndarray,
                         output_dir: str):
    """Create and save visualization plots"""
    print("\nGenerating visualizations...")
    
    # 1. Label Distribution
    plt.figure(figsize=(10, 6))
    label_counts = df['label'].value_counts()
    colors = ['#4caf50', '#ff1744']
    plt.pie(label_counts.values, labels=['Real News', 'Fake News'], 
            colors=colors, autopct='%1.1f%%', startangle=90,
            explode=(0.05, 0.05))
    plt.title('Dataset Label Distribution', fontsize=14, fontweight='bold')
    plt.savefig(os.path.join(output_dir, 'label_distribution.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Confusion Matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Real', 'Fake'],
                yticklabels=['Real', 'Fake'])
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. ROC Curve
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='#1e88e5', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve', 
              fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.savefig(os.path.join(output_dir, 'roc_curve.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Prediction Probability Distribution
    plt.figure(figsize=(10, 6))
    plt.hist(y_proba[y_test == 0], bins=50, alpha=0.7, 
             label='Real News', color='#4caf50')
    plt.hist(y_proba[y_test == 1], bins=50, alpha=0.7, 
             label='Fake News', color='#ff1744')
    plt.xlabel('Predicted Probability (Fake)')
    plt.ylabel('Count')
    plt.title('Prediction Probability Distribution', 
              fontsize=14, fontweight='bold')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'probability_distribution.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Text Length Distribution
    plt.figure(figsize=(10, 6))
    df['text_length'] = df['cleaned_text'].str.len()
    
    real_lengths = df[df['label'] == 0]['text_length']
    fake_lengths = df[df['label'] == 1]['text_length']
    
    plt.hist(real_lengths, bins=50, alpha=0.7, label='Real News', color='#4caf50')
    plt.hist(fake_lengths, bins=50, alpha=0.7, label='Fake News', color='#ff1744')
    plt.xlabel('Text Length (characters)')
    plt.ylabel('Count')
    plt.title('Text Length Distribution by Label', fontsize=14, fontweight='bold')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'text_length_distribution.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Visualizations saved to {output_dir}")


def generate_report(metrics: dict, output_dir: str, training_time: float):
    """Generate training report"""
    report_path = os.path.join(output_dir, 'training_report.txt')
    
    with open(report_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("TRUTHLENS TRAINING REPORT\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Training Time: {training_time:.2f} seconds\n\n")
        
        f.write("-"*70 + "\n")
        f.write("MODEL PERFORMANCE METRICS\n")
        f.write("-"*70 + "\n\n")
        
        f.write(f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)\n")
        f.write(f"Precision: {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)\n")
        f.write(f"Recall:    {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)\n")
        f.write(f"F1 Score:  {metrics['f1']:.4f} ({metrics['f1']*100:.2f}%)\n")
        f.write(f"ROC AUC:   {metrics['roc_auc']:.4f} ({metrics['roc_auc']*100:.2f}%)\n\n")
        
        f.write("-"*70 + "\n")
        f.write("CONFUSION MATRIX\n")
        f.write("-"*70 + "\n\n")
        
        cm = metrics['confusion_matrix']
        f.write(f"                 Predicted\n")
        f.write(f"                 Real    Fake\n")
        f.write(f"Actual Real     {cm[0][0]:5d}   {cm[0][1]:5d}\n")
        f.write(f"       Fake     {cm[1][0]:5d}   {cm[1][1]:5d}\n\n")
        
        f.write("-"*70 + "\n")
        f.write("CLASSIFICATION REPORT\n")
        f.write("-"*70 + "\n\n")
        f.write(metrics['classification_report'])
        
        f.write("\n" + "="*70 + "\n")
        f.write("END OF REPORT\n")
        f.write("="*70 + "\n")
    
    print(f"Training report saved to {report_path}")


def train_model(sample_size: int = None, model_type: str = 'ensemble', 
                compare_models: bool = False):
    """
    Main training function
    
    Args:
        sample_size: Number of samples to use (None for all data)
        model_type: Type of model to train
        compare_models: Whether to compare multiple model types
    """
    print_banner()
    
    start_time = time.time()
    
    # Step 1: Load and preprocess data
    print("\n" + "="*70)
    print("STEP 1: DATA LOADING AND PREPROCESSING")
    print("="*70)
    
    df, X_train, X_test, y_train, y_test = prepare_data_for_training(
        sample_size=sample_size
    )
    
    # Step 2: Train model(s)
    print("\n" + "="*70)
    print("STEP 2: MODEL TRAINING")
    print("="*70)
    
    if compare_models:
        # Compare multiple models
        results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
        
        # Find best model
        best_model_name = max(results.keys(), 
                             key=lambda k: results[k]['eval_metrics']['f1'])
        best_detector = results[best_model_name]['model']
        best_metrics = results[best_model_name]['eval_metrics']
        
        print(f"\n✅ Best model: {best_model_name.upper()}")
    else:
        # Train single model
        detector = FakeNewsDetector(model_type=model_type)
        detector.train(X_train, y_train)
        best_metrics = detector.evaluate(X_test, y_test)
        best_detector = detector
    
    # Step 3: Get predictions for visualization
    print("\n" + "="*70)
    print("STEP 3: GENERATING PREDICTIONS")
    print("="*70)
    
    y_pred, y_proba = best_detector.predict(X_test)
    
    # Step 4: Create visualizations
    print("\n" + "="*70)
    print("STEP 4: CREATING VISUALIZATIONS")
    print("="*70)
    
    create_visualizations(df, y_test, y_pred, y_proba, OUTPUTS_DIR)
    
    # Step 5: Save model
    print("\n" + "="*70)
    print("STEP 5: SAVING MODEL")
    print("="*70)
    
    best_detector.save_model()
    
    # Step 6: Get important features
    print("\n" + "="*70)
    print("STEP 6: ANALYZING FEATURE IMPORTANCE")
    print("="*70)
    
    try:
        features = best_detector.get_important_features(top_n=15)
        
        print("\nTop indicators of FAKE news:")
        for word, score in features['fake_indicators'][:10]:
            print(f"  • {word}: {score:.4f}")
        
        print("\nTop indicators of REAL news:")
        for word, score in features['real_indicators'][:10]:
            print(f"  • {word}: {score:.4f}")
    except Exception as e:
        print(f"Could not extract feature importance: {e}")
    
    # Step 7: Generate report
    training_time = time.time() - start_time
    generate_report(best_metrics, OUTPUTS_DIR, training_time)
    
    # Step 8: Test with sample predictions
    print("\n" + "="*70)
    print("STEP 7: SAMPLE PREDICTIONS")
    print("="*70)
    
    test_texts = [
        "Scientists confirm new vaccine is safe after extensive clinical trials.",
        "SHOCKING: Government hiding TRUTH about 5G! Share before they DELETE!",
        "Stock market closes with modest gains following Fed announcement.",
        "You won't BELIEVE what this politician said! The truth will SHOCK you!"
    ]
    
    sentiment_analyzer = SentimentEmotionAnalyzer(use_transformers=False)
    risk_scorer = RiskScorer(
        fake_news_detector=best_detector,
        sentiment_analyzer=sentiment_analyzer
    )
    
    for text in test_texts:
        assessment = risk_scorer.assess(text)
        print(f"\nText: {text[:60]}...")
        print(f"  → Classification: {'FAKE' if assessment.fake_news_prediction == 1 else 'REAL'} "
              f"({assessment.fake_news_probability:.1%})")
        print(f"  → Risk Level: {assessment.risk_level.value} ({assessment.risk_score:.1%})")
    
    # Final summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"\n✅ Model saved to: {MODELS_DIR}")
    print(f"✅ Visualizations saved to: {OUTPUTS_DIR}")
    print(f"✅ Training time: {training_time:.2f} seconds")
    print(f"\n📊 Final Model Performance:")
    print(f"   Accuracy:  {best_metrics['accuracy']:.2%}")
    print(f"   F1 Score:  {best_metrics['f1']:.2%}")
    print(f"   ROC AUC:   {best_metrics['roc_auc']:.2%}")
    print(f"\n🚀 Run 'streamlit run app.py' to launch the dashboard!")
    
    return best_detector, best_metrics


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='TruthLens Model Training')
    
    parser.add_argument('--sample-size', type=int, default=None,
                       help='Number of samples to use (default: all)')
    parser.add_argument('--model-type', type=str, default='ensemble',
                       choices=['logistic', 'random_forest', 'naive_bayes', 
                               'svm', 'gradient_boosting', 'ensemble'],
                       help='Model type to train (default: ensemble)')
    parser.add_argument('--compare', action='store_true',
                       help='Compare multiple model types')
    parser.add_argument('--quick', action='store_true',
                       help='Quick training with 2000 samples')
    
    args = parser.parse_args()
    
    sample_size = args.sample_size
    if args.quick:
        sample_size = 2000
    
    train_model(
        sample_size=sample_size,
        model_type=args.model_type,
        compare_models=args.compare
    )


if __name__ == "__main__":
    main()
