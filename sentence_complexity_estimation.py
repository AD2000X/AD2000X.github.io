"""
Sentence Complexity Estimation Methods
======================================

This module implements multiple methods for estimating the true proportion
of simple sentences in datasets, accounting for potential label noise.

Methods implemented:
1. Naive Estimate: Direct proportion from labels
2. Similarity-based: Using text features to identify mislabeled samples
3. Classifier-based: Train on clean subsets (Vikidia vs Wikipedia)
4. Ensemble Method: Combine multiple approaches for robust estimation

Dataset Structure:
- ID: Contains source info (wiki- for Wikipedia, viki- for Vikidia)
- Name: Article name
- Sentence: The sentence text
- Label: 0=complex, 1=simple
- LengthWords: Word count
- LengthChars: Character count
"""

import pandas as pd
import numpy as np
from collections import Counter
import re
import warnings
warnings.filterwarnings('ignore')

# Try to import optional dependencies
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available. Some methods will be limited.")

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


def load_data(csv_file):
    """Load dataset from CSV file."""
    return pd.read_csv(csv_file)


def extract_source(df):
    """Extract source information from ID column."""
    df = df.copy()
    df['source'] = df['ID'].apply(lambda x: 'vikidia' if x.startswith('viki') else 'wikipedia')
    return df


def compute_text_features(df, language='en'):
    """
    Compute linguistic complexity features for each sentence.

    Features:
    - avg_word_length: Average word length (longer words = more complex)
    - type_token_ratio: Vocabulary diversity
    - sentence_length_normalized: Normalized sentence length
    - punctuation_density: Punctuation marks per word
    - numeric_density: Numbers per word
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

    df['avg_word_length'] = df['Sentence'].apply(avg_word_length)
    df['type_token_ratio'] = df['Sentence'].apply(type_token_ratio)
    df['sentence_length_norm'] = df['LengthWords'] / df['LengthWords'].max()
    df['punctuation_density'] = df['Sentence'].apply(punctuation_density)
    df['numeric_density'] = df['Sentence'].apply(numeric_density)

    return df


def naive_estimate(df):
    """
    Method 1: Naive Estimate
    Simply compute the proportion of Label=1 in the dataset.
    """
    return df['Label'].mean()


def similarity_based_estimate(df, sample_size=10000):
    """
    Method 2: Similarity-Based Estimation

    Key insight: Vikidia (viki-) sentences should be genuinely simple,
    while Wikipedia (wiki-) sentences labeled as simple might be noisy.

    Approach:
    1. Use Vikidia simple sentences as "ground truth" simple
    2. Compare Wikipedia sentences to this reference
    3. Estimate noise rate based on feature distribution overlap
    """
    df = extract_source(df)
    df = compute_text_features(df)

    # Get clean reference sets
    vikidia_simple = df[(df['source'] == 'vikidia') & (df['Label'] == 1)]
    wikipedia_simple = df[(df['source'] == 'wikipedia') & (df['Label'] == 1)]
    wikipedia_complex = df[(df['source'] == 'wikipedia') & (df['Label'] == 0)]

    if len(vikidia_simple) == 0 or len(wikipedia_simple) == 0:
        print("Warning: Cannot compute similarity-based estimate - insufficient data")
        return naive_estimate(df)

    # Sample for efficiency
    if len(vikidia_simple) > sample_size:
        vikidia_simple = vikidia_simple.sample(n=sample_size, random_state=42)
    if len(wikipedia_simple) > sample_size:
        wikipedia_simple = wikipedia_simple.sample(n=sample_size, random_state=42)

    # Compute feature-based complexity scores
    features = ['avg_word_length', 'LengthWords', 'punctuation_density']

    # Get feature statistics from clean Vikidia simple sentences
    viki_means = vikidia_simple[features].mean()
    viki_stds = vikidia_simple[features].std()

    # Compute z-scores for Wikipedia simple sentences
    def compute_complexity_score(row):
        z_scores = []
        for feat in features:
            z = (row[feat] - viki_means[feat]) / (viki_stds[feat] + 1e-8)
            z_scores.append(z)
        return np.mean(z_scores)

    wikipedia_simple = wikipedia_simple.copy()
    wikipedia_simple['complexity_score'] = wikipedia_simple.apply(compute_complexity_score, axis=1)

    # Estimate proportion of "truly simple" Wikipedia sentences
    # Using threshold: if z-score > 2, likely mislabeled
    threshold = 1.5
    likely_mislabeled = (wikipedia_simple['complexity_score'] > threshold).mean()

    # Calculate corrected estimate
    n_total = len(df)
    n_label_1 = (df['Label'] == 1).sum()
    n_wiki_simple = len(df[(df['source'] == 'wikipedia') & (df['Label'] == 1)])

    # Estimate true simple count
    estimated_noise_in_wiki_simple = n_wiki_simple * likely_mislabeled
    estimated_true_simple = n_label_1 - estimated_noise_in_wiki_simple

    corrected_proportion = estimated_true_simple / n_total

    return {
        'corrected_proportion': corrected_proportion,
        'noise_rate_estimate': likely_mislabeled,
        'vikidia_sample_size': len(vikidia_simple),
        'wikipedia_simple_sample_size': len(wikipedia_simple)
    }


def classifier_based_estimate(df, sample_size=50000):
    """
    Method 3: Classifier-Based Estimation

    Approach:
    1. Train a classifier on "clean" subsets:
       - Vikidia (viki-) sentences as ground truth simple (Label=1)
       - Wikipedia sentences labeled as complex (Label=0) as ground truth complex
    2. Apply classifier to all data
    3. Use classifier predictions to estimate true proportion
    """
    if not SKLEARN_AVAILABLE:
        print("scikit-learn not available. Returning naive estimate.")
        return naive_estimate(df)

    df = extract_source(df)
    df = compute_text_features(df)

    # Define clean training sets
    # Clean simple: Vikidia sentences (designed for children, truly simple)
    clean_simple = df[df['source'] == 'vikidia'].copy()
    clean_simple['clean_label'] = 1

    # Clean complex: Wikipedia sentences labeled as complex (high confidence)
    clean_complex = df[(df['source'] == 'wikipedia') & (df['Label'] == 0)].copy()
    clean_complex['clean_label'] = 0

    print(f"Clean simple (Vikidia): {len(clean_simple)}")
    print(f"Clean complex (Wikipedia L=0): {len(clean_complex)}")

    if len(clean_simple) < 100 or len(clean_complex) < 100:
        print("Insufficient clean data for classifier training")
        return naive_estimate(df)

    # Balance and sample the training data
    n_samples = min(sample_size, len(clean_simple), len(clean_complex))
    clean_simple_sampled = clean_simple.sample(n=n_samples, random_state=42)
    clean_complex_sampled = clean_complex.sample(n=n_samples, random_state=42)

    train_data = pd.concat([clean_simple_sampled, clean_complex_sampled])

    # Prepare features
    feature_cols = ['avg_word_length', 'type_token_ratio', 'LengthWords',
                    'LengthChars', 'punctuation_density', 'numeric_density']

    X_train = train_data[feature_cols].values
    y_train = train_data['clean_label'].values

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train classifier
    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(X_train_scaled, y_train)

    # Cross-validation score
    cv_scores = cross_val_score(clf, X_train_scaled, y_train, cv=5)
    print(f"Classifier CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

    # Apply to full dataset
    X_all = df[feature_cols].values
    X_all_scaled = scaler.transform(X_all)

    # Get predictions and probabilities
    predictions = clf.predict(X_all_scaled)
    probabilities = clf.predict_proba(X_all_scaled)[:, 1]  # P(simple)

    # Method 3a: Hard prediction estimate
    hard_estimate = predictions.mean()

    # Method 3b: Soft prediction estimate (expected value)
    soft_estimate = probabilities.mean()

    # Method 3c: Confidence-weighted estimate
    # Only count high-confidence predictions
    high_conf_mask = (probabilities > 0.8) | (probabilities < 0.2)
    if high_conf_mask.sum() > 0:
        conf_estimate = predictions[high_conf_mask].mean()
    else:
        conf_estimate = soft_estimate

    return {
        'hard_prediction_estimate': hard_estimate,
        'soft_prediction_estimate': soft_estimate,
        'confidence_weighted_estimate': conf_estimate,
        'cv_accuracy': cv_scores.mean(),
        'feature_importance': dict(zip(feature_cols, clf.coef_[0]))
    }


def ensemble_estimate(df, sample_size=10000):
    """
    Method 4: Ensemble Estimation

    Combines multiple methods with weighted averaging based on
    method reliability estimates.
    """
    results = {}

    # Get all estimates
    naive = naive_estimate(df)
    results['naive'] = naive

    similarity = similarity_based_estimate(df, sample_size)
    if isinstance(similarity, dict):
        results['similarity'] = similarity['corrected_proportion']
        results['similarity_details'] = similarity
    else:
        results['similarity'] = similarity

    if SKLEARN_AVAILABLE:
        classifier = classifier_based_estimate(df, sample_size)
        if isinstance(classifier, dict):
            results['classifier_hard'] = classifier['hard_prediction_estimate']
            results['classifier_soft'] = classifier['soft_prediction_estimate']
            results['classifier_conf'] = classifier['confidence_weighted_estimate']
            results['classifier_details'] = classifier
        else:
            results['classifier_hard'] = classifier
            results['classifier_soft'] = classifier
            results['classifier_conf'] = classifier

    # Compute ensemble estimate with weights
    # Weight based on method reliability:
    # - Naive: low weight (doesn't account for noise)
    # - Similarity: medium weight (accounts for feature differences)
    # - Classifier: higher weight (trained on clean data)

    weights = {
        'naive': 0.1,
        'similarity': 0.3,
        'classifier_soft': 0.6
    }

    weighted_sum = 0
    weight_total = 0
    for method, weight in weights.items():
        if method in results and not isinstance(results[method], dict):
            weighted_sum += weight * results[method]
            weight_total += weight

    if weight_total > 0:
        results['ensemble'] = weighted_sum / weight_total
    else:
        results['ensemble'] = naive

    return results


def analyze_label_noise(df):
    """
    Analyze potential label noise in the dataset.

    Returns statistics about suspicious labels.
    """
    df = extract_source(df)
    df = compute_text_features(df)

    analysis = {}

    # Check Vikidia sentences labeled as complex (suspicious)
    viki_complex = df[(df['source'] == 'vikidia') & (df['Label'] == 0)]
    analysis['vikidia_complex_count'] = len(viki_complex)
    analysis['vikidia_complex_pct'] = len(viki_complex) / len(df[df['source'] == 'vikidia']) * 100

    # Check Wikipedia sentences labeled as simple with high complexity features
    wiki_simple = df[(df['source'] == 'wikipedia') & (df['Label'] == 1)]

    # Flag as suspicious if: long sentence + long words + high punctuation
    length_threshold = df['LengthWords'].quantile(0.9)
    word_len_threshold = df['avg_word_length'].quantile(0.9)

    suspicious_wiki_simple = wiki_simple[
        (wiki_simple['LengthWords'] > length_threshold) &
        (wiki_simple['avg_word_length'] > word_len_threshold)
    ]

    analysis['suspicious_wiki_simple_count'] = len(suspicious_wiki_simple)
    if len(wiki_simple) > 0:
        analysis['suspicious_wiki_simple_pct'] = len(suspicious_wiki_simple) / len(wiki_simple) * 100
    else:
        analysis['suspicious_wiki_simple_pct'] = 0

    # Overall noise estimate
    total_suspicious = len(viki_complex) + len(suspicious_wiki_simple)
    analysis['estimated_noise_rate'] = total_suspicious / len(df) * 100

    return analysis


def print_report(df, dataset_name="Dataset"):
    """Generate comprehensive report for a dataset."""
    print(f"\n{'='*60}")
    print(f"ANALYSIS REPORT: {dataset_name}")
    print(f"{'='*60}")

    print(f"\n--- Basic Statistics ---")
    print(f"Total sentences: {len(df):,}")
    print(f"Label distribution:")
    print(f"  Simple (1): {(df['Label']==1).sum():,} ({df['Label'].mean()*100:.2f}%)")
    print(f"  Complex (0): {(df['Label']==0).sum():,} ({(1-df['Label'].mean())*100:.2f}%)")

    # Source distribution
    df_src = extract_source(df)
    print(f"\nSource distribution:")
    for src in df_src['source'].unique():
        src_data = df_src[df_src['source'] == src]
        print(f"  {src}: {len(src_data):,} sentences")
        print(f"    Simple: {(src_data['Label']==1).sum():,} ({src_data['Label'].mean()*100:.2f}%)")

    print(f"\n--- Label Noise Analysis ---")
    noise_analysis = analyze_label_noise(df)
    print(f"Vikidia sentences labeled complex: {noise_analysis['vikidia_complex_count']:,} ({noise_analysis['vikidia_complex_pct']:.2f}%)")
    print(f"Suspicious Wikipedia simple: {noise_analysis['suspicious_wiki_simple_count']:,} ({noise_analysis['suspicious_wiki_simple_pct']:.2f}%)")
    print(f"Estimated overall noise rate: {noise_analysis['estimated_noise_rate']:.2f}%")

    print(f"\n--- Estimation Methods ---")

    # Method 1: Naive
    naive = naive_estimate(df)
    print(f"\n1. Naive Estimate: {naive:.4f} ({naive*100:.2f}%)")

    # Method 2: Similarity-based
    print(f"\n2. Similarity-Based Estimate:")
    similarity = similarity_based_estimate(df)
    if isinstance(similarity, dict):
        print(f"   Corrected proportion: {similarity['corrected_proportion']:.4f} ({similarity['corrected_proportion']*100:.2f}%)")
        print(f"   Estimated noise rate in Wiki simple: {similarity['noise_rate_estimate']*100:.2f}%")
    else:
        print(f"   Estimate: {similarity:.4f}")

    # Method 3: Classifier-based
    if SKLEARN_AVAILABLE:
        print(f"\n3. Classifier-Based Estimate:")
        classifier = classifier_based_estimate(df)
        if isinstance(classifier, dict):
            print(f"   Hard prediction: {classifier['hard_prediction_estimate']:.4f} ({classifier['hard_prediction_estimate']*100:.2f}%)")
            print(f"   Soft prediction: {classifier['soft_prediction_estimate']:.4f} ({classifier['soft_prediction_estimate']*100:.2f}%)")
            print(f"   Confidence-weighted: {classifier['confidence_weighted_estimate']:.4f} ({classifier['confidence_weighted_estimate']*100:.2f}%)")
            print(f"\n   Feature importance (for simplicity prediction):")
            for feat, imp in sorted(classifier['feature_importance'].items(), key=lambda x: abs(x[1]), reverse=True):
                direction = "simpler" if imp > 0 else "complex"
                print(f"     {feat}: {imp:+.4f} (higher = {direction})")

    # Method 4: Ensemble
    print(f"\n4. Ensemble Estimate:")
    ensemble = ensemble_estimate(df)
    print(f"   Final estimate: {ensemble['ensemble']:.4f} ({ensemble['ensemble']*100:.2f}%)")

    print(f"\n--- Summary ---")
    print(f"Naive estimate:    {naive*100:.2f}%")
    if isinstance(similarity, dict):
        print(f"Similarity-based:  {similarity['corrected_proportion']*100:.2f}%")
    if SKLEARN_AVAILABLE and isinstance(classifier, dict):
        print(f"Classifier-based:  {classifier['soft_prediction_estimate']*100:.2f}%")
    print(f"Ensemble:          {ensemble['ensemble']*100:.2f}%")

    return {
        'naive': naive,
        'similarity': similarity,
        'classifier': classifier if SKLEARN_AVAILABLE else None,
        'ensemble': ensemble,
        'noise_analysis': noise_analysis
    }


def create_visualizations(en_results, fr_results, save_path='figures'):
    """Create visualization plots for the analysis."""
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib not available. Skipping visualizations.")
        return

    import os
    os.makedirs(save_path, exist_ok=True)

    # Plot 1: Comparison of estimation methods
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    methods = ['Naive', 'Similarity', 'Classifier', 'Ensemble']

    for ax, (results, name) in zip(axes, [(en_results, 'English'), (fr_results, 'French')]):
        values = [
            results['naive'],
            results['similarity']['corrected_proportion'] if isinstance(results['similarity'], dict) else results['similarity'],
            results['classifier']['soft_prediction_estimate'] if results['classifier'] else results['naive'],
            results['ensemble']['ensemble']
        ]
        values = [v * 100 for v in values]  # Convert to percentage

        colors = ['#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4']
        bars = ax.bar(methods, values, color=colors, edgecolor='black', linewidth=1.2)

        ax.set_ylabel('Estimated % Simple Sentences', fontsize=12)
        ax.set_title(f'{name} Dataset', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 100)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f'{val:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

        ax.axhline(y=values[0], color='red', linestyle='--', alpha=0.5, label='Naive baseline')
        ax.legend()

    plt.suptitle('Comparison of Simple Sentence Proportion Estimation Methods',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{save_path}/estimation_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved: {save_path}/estimation_comparison.png")


def main():
    """Main function to run the analysis."""
    print("="*60)
    print("SENTENCE COMPLEXITY ESTIMATION ANALYSIS")
    print("="*60)

    # Try to load data
    try:
        en = load_data("data/En-Dataset.csv")
        fr = load_data("data/Fr-Dataset.csv")
        print(f"\nLoaded English dataset: {len(en):,} sentences")
        print(f"Loaded French dataset: {len(fr):,} sentences")
    except FileNotFoundError:
        print("\nData files not found. Creating sample data for demonstration...")
        en, fr = create_sample_data()

    # Run analysis
    en_results = print_report(en, "English Dataset")
    fr_results = print_report(fr, "French Dataset")

    # Create visualizations
    if MATPLOTLIB_AVAILABLE:
        create_visualizations(en_results, fr_results)

    return en_results, fr_results


def create_sample_data():
    """Create sample data for demonstration when real data is unavailable."""
    np.random.seed(42)

    # Sample data structure based on the actual dataset
    n_en = 1000
    n_fr = 1000

    # English sample
    en_data = {
        'ID': [f'wiki-{i}' if i % 3 != 0 else f'viki-{i}' for i in range(n_en)],
        'Name': [f'Article_{i}' for i in range(n_en)],
        'Sentence': [f'This is sample sentence number {i} with varying complexity.' * (1 + i % 3) for i in range(n_en)],
        'Label': np.random.choice([0, 1], size=n_en, p=[0.06, 0.94]),
        'LengthWords': np.random.randint(8, 50, n_en),
        'LengthChars': np.random.randint(40, 300, n_en)
    }

    # French sample
    fr_data = {
        'ID': [f'wiki-{i}' if i % 4 != 0 else f'viki-{i}' for i in range(n_fr)],
        'Name': [f'Article_{i}' for i in range(n_fr)],
        'Sentence': [f'Ceci est une phrase exemple numéro {i}.' * (1 + i % 3) for i in range(n_fr)],
        'Label': np.random.choice([0, 1], size=n_fr, p=[0.13, 0.87]),
        'LengthWords': np.random.randint(10, 60, n_fr),
        'LengthChars': np.random.randint(50, 350, n_fr)
    }

    return pd.DataFrame(en_data), pd.DataFrame(fr_data)


if __name__ == "__main__":
    main()
