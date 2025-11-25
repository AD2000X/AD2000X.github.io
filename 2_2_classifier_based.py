"""
2-2. Classifier-Based Estimation Method
=======================================

Design a better estimation method using a simple classifier
trained on clean subsets.

Key Insight:
- We can identify "clean" labeled data:
  - Vikidia sentences (designed for children) = truly simple
  - Wikipedia sentences labeled as complex = truly complex
- Train a classifier on these clean subsets
- Apply to full dataset to estimate true proportions

Approach:
1. Create clean training set:
   - Positive (Simple): All Vikidia sentences
   - Negative (Complex): Wikipedia sentences labeled as complex (Label=0)
2. Train logistic regression classifier on linguistic features
3. Apply classifier to entire dataset
4. Use predictions/probabilities to estimate true proportion
"""

# ============================================================
# INSTALL (run in terminal if packages not installed)
# ============================================================
# pip install pandas numpy scikit-learn

# ============================================================
# IMPORT
# ============================================================
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix


# ============================================================
# DATA LOADING & PREPROCESSING
# ============================================================
def load_data(csv_file):
    """Load dataset from CSV file."""
    return pd.read_csv(csv_file)


def extract_source(df):
    """
    Extract source information from ID column.
    """
    df = df.copy()
    df['source'] = df['ID'].apply(lambda x: 'vikidia' if str(x).startswith('viki') else 'wikipedia')
    return df


def compute_text_features(df):
    """
    Compute linguistic complexity features for each sentence.

    Features:
    - avg_word_length: Average word length (longer words = more complex)
    - type_token_ratio: Vocabulary diversity (unique words / total words)
    - punctuation_density: Punctuation marks per word
    - numeric_density: Numbers per word
    - sentence_length_norm: Normalized sentence length
    """
    df = df.copy()

    def avg_word_length(text):
        words = str(text).split()
        if len(words) == 0:
            return 0
        return np.mean([len(w) for w in words])

    def type_token_ratio(text):
        words = str(text).lower().split()
        if len(words) == 0:
            return 0
        return len(set(words)) / len(words)

    def punctuation_density(text):
        text = str(text)
        words = text.split()
        if len(words) == 0:
            return 0
        punct_count = sum(1 for c in text if c in '.,;:!?()[]{}"-\'')
        return punct_count / len(words)

    def numeric_density(text):
        text = str(text)
        words = text.split()
        if len(words) == 0:
            return 0
        num_count = sum(1 for c in text if c.isdigit())
        return num_count / len(words)

    print("Computing text features...")
    df['avg_word_length'] = df['Sentence'].apply(avg_word_length)
    df['type_token_ratio'] = df['Sentence'].apply(type_token_ratio)
    df['sentence_length_norm'] = df['LengthWords'] / df['LengthWords'].max()
    df['punctuation_density'] = df['Sentence'].apply(punctuation_density)
    df['numeric_density'] = df['Sentence'].apply(numeric_density)
    print("Done!")

    return df


# ============================================================
# METHOD 2-2: CLASSIFIER-BASED ESTIMATION
# ============================================================
def classifier_based_estimate(df, sample_size=30000):
    """
    Classifier-Based Estimation Method

    Train a classifier on clean data (Vikidia=simple, Wikipedia-complex=complex)
    and apply to full dataset to estimate true proportions.

    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset with columns: ID, Sentence, Label, LengthWords, LengthChars
    sample_size : int
        Maximum samples per class for training (for balanced training)

    Returns:
    --------
    dict
        Dictionary containing:
        - hard_estimate: Proportion based on hard predictions
        - soft_estimate: Proportion based on probability predictions (expected value)
        - confidence_weighted: Estimate using only high-confidence predictions
        - cv_accuracy: Cross-validation accuracy of the classifier
        - feature_importance: Coefficients showing feature importance
    """
    print("\n--- Classifier-Based Estimation ---")

    # Step 1: Extract source and compute features
    df = extract_source(df)
    df = compute_text_features(df)

    # Step 2: Define clean training sets
    # Clean simple: Vikidia sentences (designed for children, truly simple)
    clean_simple = df[df['source'] == 'vikidia'].copy()
    clean_simple['clean_label'] = 1

    # Clean complex: Wikipedia sentences labeled as complex (high confidence correct)
    clean_complex = df[(df['source'] == 'wikipedia') & (df['Label'] == 0)].copy()
    clean_complex['clean_label'] = 0

    print(f"\nClean training data:")
    print(f"  Simple (Vikidia): {len(clean_simple):,}")
    print(f"  Complex (Wikipedia L=0): {len(clean_complex):,}")

    if len(clean_simple) < 100 or len(clean_complex) < 100:
        print("Error: Insufficient clean data for classifier training!")
        naive = df['Label'].mean()
        return {'hard_estimate': naive, 'soft_estimate': naive, 'confidence_weighted': naive}

    # Step 3: Balance and sample the training data
    n_samples = min(sample_size, len(clean_simple), len(clean_complex))
    clean_simple_sampled = clean_simple.sample(n=n_samples, random_state=42)
    clean_complex_sampled = clean_complex.sample(n=n_samples, random_state=42)

    train_data = pd.concat([clean_simple_sampled, clean_complex_sampled])
    print(f"  Balanced training size: {len(train_data):,} ({n_samples:,} per class)")

    # Step 4: Prepare features
    feature_cols = ['avg_word_length', 'type_token_ratio', 'LengthWords',
                    'LengthChars', 'punctuation_density', 'numeric_density']

    X_train = train_data[feature_cols].values
    y_train = train_data['clean_label'].values

    # Step 5: Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Step 6: Train classifier
    print("\nTraining Logistic Regression classifier...")
    clf = LogisticRegression(random_state=42, max_iter=1000, C=1.0)
    clf.fit(X_train_scaled, y_train)

    # Step 7: Cross-validation
    cv_scores = cross_val_score(clf, X_train_scaled, y_train, cv=5)
    print(f"Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

    # Step 8: Apply to full dataset
    print("\nApplying classifier to full dataset...")
    X_all = df[feature_cols].values
    X_all_scaled = scaler.transform(X_all)

    predictions = clf.predict(X_all_scaled)
    probabilities = clf.predict_proba(X_all_scaled)[:, 1]  # P(simple)

    # Step 9: Compute different estimates
    # Hard prediction: based on class predictions (threshold=0.5)
    hard_estimate = predictions.mean()

    # Soft prediction: expected value using probabilities
    soft_estimate = probabilities.mean()

    # Confidence-weighted: only count high-confidence predictions
    high_conf_mask = (probabilities > 0.8) | (probabilities < 0.2)
    if high_conf_mask.sum() > 0:
        conf_estimate = predictions[high_conf_mask].mean()
        n_high_conf = high_conf_mask.sum()
    else:
        conf_estimate = soft_estimate
        n_high_conf = 0

    print(f"\nPrediction Statistics:")
    print(f"  Total sentences: {len(df):,}")
    print(f"  Predicted simple (hard): {predictions.sum():,} ({hard_estimate*100:.2f}%)")
    print(f"  Mean probability: {soft_estimate:.4f}")
    print(f"  High-confidence predictions: {n_high_conf:,} ({n_high_conf/len(df)*100:.1f}%)")

    # Step 10: Feature importance
    feature_importance = dict(zip(feature_cols, clf.coef_[0]))

    print(f"\nFeature Importance (for predicting 'simple'):")
    for feat, imp in sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True):
        direction = "→ simpler" if imp > 0 else "→ complex"
        print(f"  {feat}: {imp:+.4f} (higher value {direction})")

    # Naive estimate for comparison
    naive_estimate = df['Label'].mean()

    return {
        'hard_estimate': hard_estimate,
        'soft_estimate': soft_estimate,
        'confidence_weighted': conf_estimate,
        'naive_estimate': naive_estimate,
        'cv_accuracy': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'feature_importance': feature_importance,
        'n_training_samples': len(train_data),
        'n_high_confidence': n_high_conf,
        'probabilities': probabilities
    }


def show_prediction_distribution(results, dataset_name="Dataset"):
    """
    Display histogram of prediction probabilities.
    """
    try:
        import matplotlib.pyplot as plt

        probs = results['probabilities']

        plt.figure(figsize=(10, 5))
        plt.hist(probs, bins=50, color='#4ecdc4', edgecolor='black', alpha=0.7)
        plt.axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Decision boundary')
        plt.axvline(x=probs.mean(), color='green', linestyle='-', linewidth=2,
                   label=f'Mean: {probs.mean():.3f}')
        plt.xlabel('Predicted Probability of Simple', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.title(f'{dataset_name} - Classifier Probability Distribution', fontweight='bold')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'probability_dist_{dataset_name.lower()}.png', dpi=150)
        plt.show()
        print(f"Saved: probability_dist_{dataset_name.lower()}.png")
    except ImportError:
        print("matplotlib not available. Skipping visualization.")


# ============================================================
# MAIN EXECUTION
# ============================================================
if __name__ == "__main__":
    print("="*60)
    print("2-2. CLASSIFIER-BASED ESTIMATION METHOD")
    print("="*60)

    # Load datasets
    try:
        en = load_data("data/En-Dataset.csv")
        fr = load_data("data/Fr-Dataset.csv")
        print(f"\nLoaded English dataset: {len(en):,} sentences")
        print(f"Loaded French dataset: {len(fr):,} sentences")
    except FileNotFoundError:
        print("\nError: Data files not found!")
        print("Please download the datasets first.")
        exit(1)

    # Run classifier-based estimation
    print("\n" + "="*60)
    print("ENGLISH DATASET")
    print("="*60)
    en_results = classifier_based_estimate(en)

    print("\n" + "="*60)
    print("FRENCH DATASET")
    print("="*60)
    fr_results = classifier_based_estimate(fr)

    # Summary
    print("\n" + "="*60)
    print("SUMMARY: CLASSIFIER-BASED ESTIMATES")
    print("="*60)

    print(f"\nEnglish Dataset:")
    print(f"  Naive Estimate:           {en_results['naive_estimate']:.4f} ({en_results['naive_estimate']*100:.2f}%)")
    print(f"  Hard Prediction Estimate: {en_results['hard_estimate']:.4f} ({en_results['hard_estimate']*100:.2f}%)")
    print(f"  Soft Prediction Estimate: {en_results['soft_estimate']:.4f} ({en_results['soft_estimate']*100:.2f}%)")
    print(f"  Confidence-Weighted:      {en_results['confidence_weighted']:.4f} ({en_results['confidence_weighted']*100:.2f}%)")
    print(f"  Classifier CV Accuracy:   {en_results['cv_accuracy']:.4f}")

    print(f"\nFrench Dataset:")
    print(f"  Naive Estimate:           {fr_results['naive_estimate']:.4f} ({fr_results['naive_estimate']*100:.2f}%)")
    print(f"  Hard Prediction Estimate: {fr_results['hard_estimate']:.4f} ({fr_results['hard_estimate']*100:.2f}%)")
    print(f"  Soft Prediction Estimate: {fr_results['soft_estimate']:.4f} ({fr_results['soft_estimate']*100:.2f}%)")
    print(f"  Confidence-Weighted:      {fr_results['confidence_weighted']:.4f} ({fr_results['confidence_weighted']*100:.2f}%)")
    print(f"  Classifier CV Accuracy:   {fr_results['cv_accuracy']:.4f}")

    # Optional: Show probability distribution
    print("\n" + "="*60)
    print("GENERATING PROBABILITY DISTRIBUTION PLOTS")
    print("="*60)
    show_prediction_distribution(en_results, "English")
    show_prediction_distribution(fr_results, "French")
