"""
2-1. Similarity-Based Estimation Method
=======================================

Design a better estimation method using similarity between
"complex" Wikipedia sentences and simple Vikidia sentences.

Key Insight:
- Vikidia (viki-) is a children's encyclopedia, so its sentences are genuinely simple
- Wikipedia (wiki-) sentences labeled as "simple" might contain noise (mislabeled)
- By comparing Wikipedia sentences to Vikidia's feature distribution,
  we can identify potentially mislabeled sentences

Approach:
1. Use Vikidia simple sentences as "ground truth" simple reference
2. Compute complexity features for all sentences
3. Calculate z-scores for Wikipedia sentences against Vikidia distribution
4. Sentences with high z-scores are likely mislabeled
5. Adjust the proportion estimate based on estimated noise rate
"""

# ============================================================
# INSTALL (run in terminal if packages not installed)
# ============================================================
# pip install pandas numpy

# ============================================================
# IMPORT
# ============================================================
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# DATA LOADING & PREPROCESSING
# ============================================================
def load_data(csv_file):
    """Load dataset from CSV file."""
    return pd.read_csv(csv_file)


def extract_source(df):
    """
    Extract source information from ID column.

    IDs starting with 'viki-' are from Vikidia (children's encyclopedia)
    IDs starting with 'wiki-' are from Wikipedia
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
    df['punctuation_density'] = df['Sentence'].apply(punctuation_density)
    df['numeric_density'] = df['Sentence'].apply(numeric_density)
    print("Done!")

    return df


# ============================================================
# METHOD 2-1: SIMILARITY-BASED ESTIMATION
# ============================================================
def similarity_based_estimate(df, sample_size=10000, threshold=1.5):
    """
    Similarity-Based Estimation Method

    Uses Vikidia sentences as ground truth for simple language,
    then identifies potentially mislabeled Wikipedia sentences
    by comparing their complexity features.

    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset with columns: ID, Sentence, Label, LengthWords, LengthChars
    sample_size : int
        Maximum number of samples to use for analysis (for efficiency)
    threshold : float
        Z-score threshold above which sentences are considered mislabeled

    Returns:
    --------
    dict
        Dictionary containing:
        - corrected_proportion: Adjusted estimate of simple sentence proportion
        - noise_rate_estimate: Estimated proportion of mislabeled Wikipedia simple sentences
        - naive_estimate: Original naive estimate for comparison
        - vikidia_stats: Statistics from Vikidia reference
    """
    print("\n--- Similarity-Based Estimation ---")

    # Step 1: Extract source and compute features
    df = extract_source(df)
    df = compute_text_features(df)

    # Step 2: Get clean reference sets
    vikidia_simple = df[(df['source'] == 'vikidia') & (df['Label'] == 1)]
    wikipedia_simple = df[(df['source'] == 'wikipedia') & (df['Label'] == 1)]
    vikidia_all = df[df['source'] == 'vikidia']

    print(f"\nData breakdown:")
    print(f"  Vikidia total: {len(vikidia_all):,}")
    print(f"  Vikidia simple (Label=1): {len(vikidia_simple):,}")
    print(f"  Wikipedia simple (Label=1): {len(wikipedia_simple):,}")

    if len(vikidia_simple) == 0:
        print("Warning: No Vikidia simple sentences found!")
        naive = df['Label'].mean()
        return {'corrected_proportion': naive, 'noise_rate_estimate': 0, 'naive_estimate': naive}

    # Step 3: Sample for efficiency
    if len(vikidia_simple) > sample_size:
        vikidia_simple_sampled = vikidia_simple.sample(n=sample_size, random_state=42)
    else:
        vikidia_simple_sampled = vikidia_simple

    if len(wikipedia_simple) > sample_size:
        wikipedia_simple_sampled = wikipedia_simple.sample(n=sample_size, random_state=42)
    else:
        wikipedia_simple_sampled = wikipedia_simple

    # Step 4: Define complexity features to compare
    features = ['avg_word_length', 'LengthWords', 'punctuation_density']

    # Step 5: Compute reference statistics from Vikidia (truly simple)
    viki_means = vikidia_simple_sampled[features].mean()
    viki_stds = vikidia_simple_sampled[features].std()

    print(f"\nVikidia Simple Reference Statistics:")
    for feat in features:
        print(f"  {feat}: mean={viki_means[feat]:.3f}, std={viki_stds[feat]:.3f}")

    # Step 6: Compute complexity z-scores for Wikipedia simple sentences
    def compute_complexity_score(row):
        """
        Compute average z-score across features.
        Higher z-score = more different from Vikidia simple = more likely mislabeled
        """
        z_scores = []
        for feat in features:
            z = (row[feat] - viki_means[feat]) / (viki_stds[feat] + 1e-8)
            z_scores.append(z)
        return np.mean(z_scores)

    wikipedia_simple_sampled = wikipedia_simple_sampled.copy()
    wikipedia_simple_sampled['complexity_score'] = wikipedia_simple_sampled.apply(
        compute_complexity_score, axis=1
    )

    # Step 7: Identify likely mislabeled sentences
    likely_mislabeled = (wikipedia_simple_sampled['complexity_score'] > threshold).mean()

    print(f"\nWikipedia 'Simple' Analysis:")
    print(f"  Mean complexity score: {wikipedia_simple_sampled['complexity_score'].mean():.3f}")
    print(f"  Std complexity score: {wikipedia_simple_sampled['complexity_score'].std():.3f}")
    print(f"  % with z-score > {threshold}: {likely_mislabeled*100:.2f}% (likely mislabeled)")

    # Step 8: Calculate corrected estimate
    n_total = len(df)
    n_label_1 = (df['Label'] == 1).sum()
    n_wiki_simple = len(wikipedia_simple)
    naive_estimate = n_label_1 / n_total

    # Estimate true simple count by subtracting estimated mislabeled
    estimated_noise_count = n_wiki_simple * likely_mislabeled
    estimated_true_simple = n_label_1 - estimated_noise_count
    corrected_proportion = estimated_true_simple / n_total

    print(f"\nCorrection Calculation:")
    print(f"  Total sentences: {n_total:,}")
    print(f"  Labeled as simple: {n_label_1:,}")
    print(f"  Wikipedia simple: {n_wiki_simple:,}")
    print(f"  Estimated mislabeled: {estimated_noise_count:,.0f}")
    print(f"  Estimated true simple: {estimated_true_simple:,.0f}")

    return {
        'corrected_proportion': corrected_proportion,
        'noise_rate_estimate': likely_mislabeled,
        'naive_estimate': naive_estimate,
        'vikidia_sample_size': len(vikidia_simple_sampled),
        'wikipedia_simple_sample_size': len(wikipedia_simple_sampled),
        'vikidia_means': viki_means.to_dict(),
        'vikidia_stds': viki_stds.to_dict(),
        'threshold': threshold
    }


def analyze_suspicious_samples(df, sample_size=10, threshold=1.5):
    """
    Display examples of potentially mislabeled sentences for manual inspection.
    """
    df = extract_source(df)
    df = compute_text_features(df)

    vikidia_simple = df[(df['source'] == 'vikidia') & (df['Label'] == 1)]
    wikipedia_simple = df[(df['source'] == 'wikipedia') & (df['Label'] == 1)]

    features = ['avg_word_length', 'LengthWords', 'punctuation_density']
    viki_means = vikidia_simple[features].mean()
    viki_stds = vikidia_simple[features].std()

    def compute_complexity_score(row):
        z_scores = []
        for feat in features:
            z = (row[feat] - viki_means[feat]) / (viki_stds[feat] + 1e-8)
            z_scores.append(z)
        return np.mean(z_scores)

    wikipedia_simple = wikipedia_simple.copy()
    wikipedia_simple['complexity_score'] = wikipedia_simple.apply(compute_complexity_score, axis=1)

    # Get most suspicious sentences
    suspicious = wikipedia_simple[wikipedia_simple['complexity_score'] > threshold].nlargest(
        sample_size, 'complexity_score'
    )

    print(f"\n--- Top {sample_size} Most Suspicious 'Simple' Wikipedia Sentences ---")
    print("(High complexity score = likely should be labeled as complex)\n")

    for idx, row in suspicious.iterrows():
        print(f"ID: {row['ID']}")
        print(f"Score: {row['complexity_score']:.2f}, Words: {row['LengthWords']}, AvgWordLen: {row['avg_word_length']:.1f}")
        print(f"Sentence: {row['Sentence'][:150]}...")
        print()


# ============================================================
# MAIN EXECUTION
# ============================================================
if __name__ == "__main__":
    print("="*60)
    print("2-1. SIMILARITY-BASED ESTIMATION METHOD")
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

    # Run similarity-based estimation
    print("\n" + "="*60)
    print("ENGLISH DATASET")
    print("="*60)
    en_results = similarity_based_estimate(en)

    print("\n" + "="*60)
    print("FRENCH DATASET")
    print("="*60)
    fr_results = similarity_based_estimate(fr)

    # Summary
    print("\n" + "="*60)
    print("SUMMARY: SIMILARITY-BASED ESTIMATES")
    print("="*60)
    print(f"\nEnglish Dataset:")
    print(f"  Naive Estimate:     {en_results['naive_estimate']:.4f} ({en_results['naive_estimate']*100:.2f}%)")
    print(f"  Corrected Estimate: {en_results['corrected_proportion']:.4f} ({en_results['corrected_proportion']*100:.2f}%)")
    print(f"  Noise Rate:         {en_results['noise_rate_estimate']*100:.2f}%")
    print(f"  Correction:         {(en_results['naive_estimate'] - en_results['corrected_proportion'])*100:.2f}%")

    print(f"\nFrench Dataset:")
    print(f"  Naive Estimate:     {fr_results['naive_estimate']:.4f} ({fr_results['naive_estimate']*100:.2f}%)")
    print(f"  Corrected Estimate: {fr_results['corrected_proportion']:.4f} ({fr_results['corrected_proportion']*100:.2f}%)")
    print(f"  Noise Rate:         {fr_results['noise_rate_estimate']*100:.2f}%")
    print(f"  Correction:         {(fr_results['naive_estimate'] - fr_results['corrected_proportion'])*100:.2f}%")

    # Show suspicious samples
    print("\n" + "="*60)
    print("EXAMPLE SUSPICIOUS SENTENCES (ENGLISH)")
    print("="*60)
    analyze_suspicious_samples(en, sample_size=5)
