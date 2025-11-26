import pandas as pd
import numpy as np


def load_data(csv_file):
    """Load dataset from CSV file."""
    data = pd.read_csv(csv_file)
    return data


def calculate_basic_statistics(df, language):
    """
    Calculate basic statistics for the dataset.

    Args:
        df: DataFrame containing the dataset
        language: str, 'English' or 'French'

    Returns:
        dict: Dictionary containing all statistics
    """
    stats = {}

    # Number of sentences
    stats['total_sentences'] = len(df)
    stats['label_0_count'] = len(df[df['Label'] == 0])
    stats['label_1_count'] = len(df[df['Label'] == 1])

    # Distribution of labels
    stats['label_0_percentage'] = (stats['label_0_count'] / stats['total_sentences']) * 100
    stats['label_1_percentage'] = (stats['label_1_count'] / stats['total_sentences']) * 100

    # IQR range of sentence lengths (using LengthWords)
    # For all sentences
    q1_all = df['LengthWords'].quantile(0.25)
    q3_all = df['LengthWords'].quantile(0.75)
    stats['iqr_all'] = (q1_all, q3_all)

    # For label 0 (simple)
    df_label_0 = df[df['Label'] == 0]
    q1_label_0 = df_label_0['LengthWords'].quantile(0.25)
    q3_label_0 = df_label_0['LengthWords'].quantile(0.75)
    stats['iqr_label_0'] = (q1_label_0, q3_label_0)

    # For label 1 (complex)
    df_label_1 = df[df['Label'] == 1]
    q1_label_1 = df_label_1['LengthWords'].quantile(0.25)
    q3_label_1 = df_label_1['LengthWords'].quantile(0.75)
    stats['iqr_label_1'] = (q1_label_1, q3_label_1)

    return stats


def print_statistics(stats, language):
    """Print formatted statistics."""
    print(f"\n{'='*70}")
    print(f"{language} Dataset - Basic Statistics")
    print(f"{'='*70}\n")

    # Number of sentences
    print(f"Number of Sentences:")
    print(f"  Total:               {stats['total_sentences']:,}")
    print(f"  Label 0 (Simple):    {stats['label_0_count']:,}")
    print(f"  Label 1 (Complex):   {stats['label_1_count']:,}")
    print()

    # Distribution of labels
    print(f"Distribution of Labels:")
    print(f"  Label 0 (Simple):    {stats['label_0_percentage']:.2f}%")
    print(f"  Label 1 (Complex):   {stats['label_1_percentage']:.2f}%")
    print()

    # IQR range of sentence lengths
    print(f"IQR Range of Sentence Lengths (in words):")
    print(f"  All sentences:       Q1={stats['iqr_all'][0]:.1f}, Q3={stats['iqr_all'][1]:.1f}")
    print(f"  Label 0 (Simple):    Q1={stats['iqr_label_0'][0]:.1f}, Q3={stats['iqr_label_0'][1]:.1f}")
    print(f"  Label 1 (Complex):   Q1={stats['iqr_label_1'][0]:.1f}, Q3={stats['iqr_label_1'][1]:.1f}")
    print()


def inspect_sample_sentences(df, language, n_samples=5):
    """
    Inspect sample sentences from both labels.

    Args:
        df: DataFrame containing the dataset
        language: str, 'English' or 'French'
        n_samples: int, number of samples to show per label
    """
    print(f"\n{'='*70}")
    print(f"{language} Dataset - Sample Sentences")
    print(f"{'='*70}\n")

    # Sample from Label 0 (simple)
    print(f"Sample SIMPLE sentences (Label 0):")
    print(f"{'-'*70}")
    label_0_samples = df[df['Label'] == 0].sample(n=min(n_samples, len(df[df['Label'] == 0])), random_state=42)
    for idx, row in label_0_samples.iterrows():
        print(f"\n{row['Sentence']}")
        print(f"  [Length: {row['LengthWords']} words, {row['LengthChars']} chars]")

    # Sample from Label 1 (complex)
    print(f"\n\nSample COMPLEX sentences (Label 1):")
    print(f"{'-'*70}")
    label_1_samples = df[df['Label'] == 1].sample(n=min(n_samples, len(df[df['Label'] == 1])), random_state=42)
    for idx, row in label_1_samples.iterrows():
        print(f"\n{row['Sentence']}")
        print(f"  [Length: {row['LengthWords']} words, {row['LengthChars']} chars]")
    print()


def analyze_complexity_differences(df, language):
    """
    Analyze and comment on differences between simple and complex sentences.

    Args:
        df: DataFrame containing the dataset
        language: str, 'English' or 'French'
    """
    print(f"\n{'='*70}")
    print(f"{language} Dataset - Complexity Analysis")
    print(f"{'='*70}\n")

    # Calculate average lengths
    avg_length_simple = df[df['Label'] == 0]['LengthWords'].mean()
    avg_length_complex = df[df['Label'] == 1]['LengthWords'].mean()

    avg_chars_simple = df[df['Label'] == 0]['LengthChars'].mean()
    avg_chars_complex = df[df['Label'] == 1]['LengthChars'].mean()

    print(f"Average Sentence Length:")
    print(f"  Simple (Label 0):    {avg_length_simple:.1f} words, {avg_chars_simple:.1f} chars")
    print(f"  Complex (Label 1):   {avg_length_complex:.1f} words, {avg_chars_complex:.1f} chars")
    print()

    print(f"Observations:")
    print(f"  1. Complex sentences are {'longer' if avg_length_complex > avg_length_simple else 'shorter'} on average")
    print(f"     ({avg_length_complex - avg_length_simple:+.1f} words difference)")
    print(f"  2. The dataset is {'highly' if df['Label'].mean() > 0.9 else 'moderately'} imbalanced")
    print(f"     ({df['Label'].mean()*100:.1f}% complex sentences)")
    print()

    print(f"Potential label noise indicators:")
    # Check for very short "complex" sentences
    short_complex = df[(df['Label'] == 1) & (df['LengthWords'] < 10)]
    print(f"  - Very short complex sentences (<10 words): {len(short_complex):,} "
          f"({len(short_complex)/len(df[df['Label']==1])*100:.2f}%)")

    # Check for very long "simple" sentences
    long_simple = df[(df['Label'] == 0) & (df['LengthWords'] > 30)]
    print(f"  - Very long simple sentences (>30 words): {len(long_simple):,} "
          f"({len(long_simple)/len(df[df['Label']==0])*100:.2f}%)")
    print()


def main():
    """Main function to run the data overview analysis."""
    try:
        # Load datasets
        print("\nLoading datasets...")
        en = load_data("data/En-Dataset.csv")
        fr = load_data("data/Fr-Dataset.csv")
        print("Datasets loaded successfully!")

        # English dataset analysis
        en_stats = calculate_basic_statistics(en, "English")
        print_statistics(en_stats, "English")
        inspect_sample_sentences(en, "English", n_samples=3)
        analyze_complexity_differences(en, "English")

        # French dataset analysis
        fr_stats = calculate_basic_statistics(fr, "French")
        print_statistics(fr_stats, "French")
        inspect_sample_sentences(fr, "French", n_samples=3)
        analyze_complexity_differences(fr, "French")

        # Summary comparison
        print(f"\n{'='*70}")
        print(f"Summary Comparison")
        print(f"{'='*70}\n")
        print(f"{'Metric':<40} {'English':>15} {'French':>15}")
        print(f"{'-'*70}")
        print(f"{'Total sentences':<40} {en_stats['total_sentences']:>15,} {fr_stats['total_sentences']:>15,}")
        print(f"{'Simple sentences (Label 0)':<40} {en_stats['label_0_count']:>15,} {fr_stats['label_0_count']:>15,}")
        print(f"{'Complex sentences (Label 1)':<40} {en_stats['label_1_count']:>15,} {fr_stats['label_1_count']:>15,}")
        print(f"{'% Complex':<40} {en_stats['label_1_percentage']:>14.2f}% {fr_stats['label_1_percentage']:>14.2f}%")
        print(f"{'-'*70}")
        print(f"{'IQR (all) - Q1':<40} {en_stats['iqr_all'][0]:>15.1f} {fr_stats['iqr_all'][0]:>15.1f}")
        print(f"{'IQR (all) - Q3':<40} {en_stats['iqr_all'][1]:>15.1f} {fr_stats['iqr_all'][1]:>15.1f}")
        print(f"{'IQR (simple) - Q1':<40} {en_stats['iqr_label_0'][0]:>15.1f} {fr_stats['iqr_label_0'][0]:>15.1f}")
        print(f"{'IQR (simple) - Q3':<40} {en_stats['iqr_label_0'][1]:>15.1f} {fr_stats['iqr_label_0'][1]:>15.1f}")
        print(f"{'IQR (complex) - Q1':<40} {en_stats['iqr_label_1'][0]:>15.1f} {fr_stats['iqr_label_1'][0]:>15.1f}")
        print(f"{'IQR (complex) - Q3':<40} {en_stats['iqr_label_1'][1]:>15.1f} {fr_stats['iqr_label_1'][1]:>15.1f}")
        print(f"{'='*70}\n")

    except FileNotFoundError as e:
        print(f"\n ERROR: Dataset files not found!")
        print(f"  {e}")
        print(f"\n  Please download the datasets from:")
        print(f"  https://github.com/Nouran-Khallaf/idem-candidate-task/releases/latest")
        print(f"\n  And place them in the data/ directory:")
        print(f"  - data/En-Dataset.csv")
        print(f"  - data/Fr-Dataset.csv\n")
    except Exception as e:
        print(f"\n ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
