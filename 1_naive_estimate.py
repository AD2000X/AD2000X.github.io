"""
1. Compute the Naïve Estimate
=============================

Simply compute the proportion of Label=1 (simple sentences) in the dataset.
This is the baseline estimate that does NOT account for label noise.

Naïve Estimate = #(Label = 1) / Total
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
# DATA LOADING
# ============================================================
def load_data(csv_file):
    """Load dataset from CSV file."""
    return pd.read_csv(csv_file)


# ============================================================
# METHOD 1: NAIVE ESTIMATE
# ============================================================
def naive_estimate(df):
    """
    Compute the Naïve Estimate: Proportion of Simple Sentences

    Formula: #(Label = 1) / total

    This method simply counts the proportion of sentences labeled as simple (1)
    without considering any potential label noise in the dataset.

    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset with 'Label' column (0=complex, 1=simple)

    Returns:
    --------
    float
        Proportion of simple sentences (between 0 and 1)
    """
    return df['Label'].mean()


def compute_naive_statistics(df, dataset_name="Dataset"):
    """
    Compute and display comprehensive naive statistics for a dataset.

    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset with 'Label', 'LengthWords', 'LengthChars' columns
    dataset_name : str
        Name of the dataset for display

    Returns:
    --------
    dict
        Dictionary containing all computed statistics
    """
    print(f"\n{'='*60}")
    print(f"{dataset_name} Statistics")
    print(f"{'='*60}")

    # 1. Number of sentences
    num_sentences = len(df)
    print(f"Total number of sentences: {num_sentences:,}")

    # 2. Distribution of 'Label'
    label_distribution = df['Label'].value_counts().sort_index()
    print(f"\nDistribution of 'Label' (0=Complex, 1=Simple):")
    for label, count in label_distribution.items():
        pct = count / num_sentences * 100
        label_name = "Simple" if label == 1 else "Complex"
        print(f"  {label_name} ({label}): {count:,} ({pct:.2f}%)")

    # 3. IQR for 'LengthWords'
    Q1_lw = df['LengthWords'].quantile(0.25)
    Q3_lw = df['LengthWords'].quantile(0.75)
    IQR_lw = Q3_lw - Q1_lw
    print(f"\nInterquartile Range (IQR) for 'LengthWords': {IQR_lw}")

    # 4. IQR for 'LengthChars'
    Q1_lc = df['LengthChars'].quantile(0.25)
    Q3_lc = df['LengthChars'].quantile(0.75)
    IQR_lc = Q3_lc - Q1_lc
    print(f"Interquartile Range (IQR) for 'LengthChars': {IQR_lc}")

    # 5. Naive Estimate
    num_simple = label_distribution.get(1, 0)
    naive_est = naive_estimate(df)

    print(f"\n--- Naïve Estimate ---")
    print(f"Number of Sentences with Label 1 (Simple): {num_simple:,}")
    print(f"Naïve Estimate (Proportion of Simple Sentences): {naive_est:.4f} ({naive_est*100:.2f}%)")

    return {
        'num_sentences': num_sentences,
        'num_simple': num_simple,
        'num_complex': label_distribution.get(0, 0),
        'naive_estimate': naive_est,
        'IQR_LengthWords': IQR_lw,
        'IQR_LengthChars': IQR_lc
    }


# ============================================================
# MAIN EXECUTION
# ============================================================
if __name__ == "__main__":
    print("="*60)
    print("1. COMPUTE THE NAÏVE ESTIMATE")
    print("="*60)

    # Load datasets
    try:
        en = load_data("data/En-Dataset.csv")
        fr = load_data("data/Fr-Dataset.csv")
        print(f"\nLoaded English dataset: {len(en):,} sentences")
        print(f"Loaded French dataset: {len(fr):,} sentences")
    except FileNotFoundError:
        print("\nError: Data files not found!")
        print("Please download the datasets first:")
        print("  mkdir -p data")
        print("  wget 'https://github.com/Nouran-Khallaf/idem-candidate-task/releases/download/data/En-Dataset.csv' -O data/En-Dataset.csv")
        print("  wget 'https://github.com/Nouran-Khallaf/idem-candidate-task/releases/download/data/Fr-Dataset.csv' -O data/Fr-Dataset.csv")
        exit(1)

    # Compute statistics for both datasets
    en_stats = compute_naive_statistics(en, "English Dataset")
    fr_stats = compute_naive_statistics(fr, "French Dataset")

    # Summary comparison
    print(f"\n{'='*60}")
    print("SUMMARY: NAÏVE ESTIMATES")
    print(f"{'='*60}")
    print(f"English Dataset Naïve Estimate: {en_stats['naive_estimate']:.4f} ({en_stats['naive_estimate']*100:.2f}%)")
    print(f"French Dataset Naïve Estimate:  {fr_stats['naive_estimate']:.4f} ({fr_stats['naive_estimate']*100:.2f}%)")
    print(f"\nNote: These estimates do NOT account for label noise.")
    print("The true proportion of simple sentences may be lower.")
