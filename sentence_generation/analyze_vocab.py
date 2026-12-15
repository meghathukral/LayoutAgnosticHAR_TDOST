import os
import joblib
from collections import Counter
from scipy.spatial.distance import jensenshannon
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download resources for nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

def load_sentences(folder_path):
    """
    Loads sentence data from joblib files in the given folder path.
    Returns a dictionary with dataset names as keys and lists of sentences as values.
    """
    sentences_dict = {}
    for filename in os.listdir(folder_path):
        if filename.endswith("tdost_llm_temporal_sentences.joblib"):
            dataset = filename.split("_")[0]
            sentences = joblib.load(os.path.join(folder_path, filename))
            sentences_dict[dataset] = sentences
    return sentences_dict

# Initialize lemmatizer and stopwords list
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def tokenize_sentence(sentence):
    """
    Tokenizes a sentence into words, removes stopwords, performs lemmatization,
    and returns a set of unique tokens.
    """
    words = word_tokenize(sentence.lower())  # Lowercasing for consistency
    tokens = [lemmatizer.lemmatize(word) for word in words if word.isalpha() and word not in stop_words]
    return set(tokens)

def cal_vocab_diff(sentences_dict, top_n=10):
    """
    Calculates vocabulary differences between datasets.
    Returns sorted vocabulary differences and the full vocabulary dictionary.
    """
    vocab_dict = {}
    
    # Tokenize and create vocabulary set for each dataset
    for dataset, sentences in sentences_dict.items():
        vocab = set()
        for sentence in sentences:
            vocab.update(tokenize_sentence(sentence))
        vocab_dict[dataset] = vocab
    
    # Calculate pairwise vocabulary differences
    results = {}
    datasets = list(vocab_dict.keys())
    
    for i in range(len(datasets)):
        for j in range(i + 1, len(datasets)):
            set1 = vocab_dict[datasets[i]]
            set2 = vocab_dict[datasets[j]]
            
            diff1_to_2 = set1 - set2
            diff2_to_1 = set2 - set1
            vocab_diff = diff1_to_2.union(diff2_to_1)
            
            # Sort and store top-N words
            results[(datasets[i], datasets[j])] = {
                'vocab_diff': vocab_diff,
                'diff_size': len(vocab_diff),
                'top_n_words': list(vocab_diff)[:top_n]  # Get top-N words
            }
    
    # Sort results by the size of vocabulary differences
    sorted_results = sorted(results.items(), key=lambda item: item[1]['diff_size'], reverse=True)
    
    return sorted_results, vocab_dict

def calculate_word_prob_distribution(sentences):
    """
    Tokenizes the sentences and calculates word probability distribution.
    Returns a dictionary of word probabilities.
    """
    word_counts = Counter()
    for sentence in sentences:
        word_counts.update(tokenize_sentence(sentence))
    
    total_words = sum(word_counts.values())
    word_probs = {word: count / total_words for word, count in word_counts.items()}
    
    return word_probs

def align_vocabularies(source_probs, target_probs):
    """
    Aligns the vocabularies of two datasets and returns equal-length probability vectors.
    """
    all_words = set(source_probs.keys()).union(set(target_probs.keys()))
    
    # Align both vocabularies and create equal-length probability vectors
    source_vector = np.array([source_probs.get(word, 0) for word in all_words])
    target_vector = np.array([target_probs.get(word, 0) for word in all_words])
    
    return source_vector, target_vector

def cal_prob_distribution_diff(sentences_dict):
    """
    Calculates Jensen-Shannon divergence for word probability distributions between datasets.
    """
    vocab_prob_dict = {}
    
    # Calculate word probability distributions for each dataset
    for dataset, sentences in sentences_dict.items():
        vocab_prob_dict[dataset] = calculate_word_prob_distribution(sentences)
    
    datasets = list(vocab_prob_dict.keys())
    
    # Calculate pairwise distribution difference (JS Divergence)
    results = {}
    
    for i in range(len(datasets)):
        for j in range(i + 1, len(datasets)):
            source_probs = vocab_prob_dict[datasets[i]]
            target_probs = vocab_prob_dict[datasets[j]]
            
            source_vector, target_vector = align_vocabularies(source_probs, target_probs)
            
            # Calculate JS Divergence
            js_divergence = jensenshannon(source_vector, target_vector)
            results[(datasets[i], datasets[j])] = js_divergence
    
    return results

if __name__ == "__main__":
    folder_path = "./sentence_generation/gpt"
    
    # Load sentences
    sentences_dict = load_sentences(folder_path)

    # Calculate vocabulary differences
    sorted_vocab_differences, vocab_dict = cal_vocab_diff(sentences_dict, top_n=10)

    print("\nVocab differences (sorted by size):")
    for (dataset1, dataset2), diff_info in sorted_vocab_differences:
        print(f"Comparison: {dataset1} vs {dataset2}")
        print(f"  - Difference size: {diff_info['diff_size']}")
        print(f"  - Top 10 words: {', '.join(diff_info['top_n_words'])}\n")

    print("Vocabulary Sizes:")
    for dataset, vocab in vocab_dict.items():
        print(f"Dataset {dataset}: {len(vocab)} unique words.")
        print(f"Dataset {dataset}: {vocab[:10]} unique words.")

    # Calculate probability distribution differences
    prob_distribution_diff = cal_prob_distribution_diff(sentences_dict)

    print("\nJensen-Shannon Divergence between datasets:")
    for key, dist in prob_distribution_diff.items():
        print(f"Dataset Pair {key}: {dist:.4f}")
