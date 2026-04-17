#!/usr/bin/env python3
"""
Tweet Preprocessing Pipeline for Sentiment Analysis
Uses NLTK to clean and prepare Twitter data
"""

import re
import nltk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from collections import Counter
import emoji
import ollama
from openai import OpenAI
from dotenv import load_dotenv
import json

# Load environment variables
load_dotenv()

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)

# Configure OpenAI to use Ollama
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

class TweetPreprocessor:
    def __init__(self):
        self.stopwords = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        
        # Common Twitter abbreviations
        self.abbreviations = {
            "u": "you",
            "r": "are",
            "ur": "your",
            "lol": "laugh out loud",
            "omg": "oh my god",
            "tbh": "to be honest",
            "idk": "i do not know",
            "imo": "in my opinion",
            "btw": "by the way",
            "thx": "thanks",
            "pls": "please",
            "ppl": "people"
        }
        
    def remove_hyperlinks(self, text):
        """Remove URLs and hyperlinks"""
        pattern = r'https?://\S+|www\.\S+'
        return re.sub(pattern, '', text)
    
    def remove_mentions(self, text):
        """Remove @mentions"""
        pattern = r'@\w+'
        return re.sub(pattern, '', text)
    
    def remove_hashtags(self, text, keep_text=True):
        """Remove # but optionally keep the text"""
        if keep_text:
            return re.sub(r'#', '', text)
        else:
            return re.sub(r'#\w+', '', text)
    
    def convert_emojis(self, text):
        """Convert emojis to text descriptions"""
        return emoji.demojize(text, delimiters=(" ", " "))
    
    def expand_abbreviations(self, text):
        """Expand common text abbreviations"""
        words = text.split()
        expanded = []
        for word in words:
            word_lower = word.lower()
            if word_lower in self.abbreviations:
                expanded.append(self.abbreviations[word_lower])
            else:
                expanded.append(word)
        return ' '.join(expanded)
    
    def remove_punctuation(self, text):
        """Remove punctuation and numbers"""
        # Keep only letters, spaces, and apostrophes
        text = re.sub(r'[^a-zA-Z\s\']', ' ', text)
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def to_lowercase(self, text):
        """Convert text to lowercase"""
        return text.lower()
    
    def remove_stopwords(self, text):
        """Remove stopwords"""
        words = text.split()
        filtered = [word for word in words if word not in self.stopwords]
        return ' '.join(filtered)
    
    def stem_words(self, text):
        """Apply stemming to words"""
        words = text.split()
        stemmed = [self.stemmer.stem(word) for word in words]
        return ' '.join(stemmed)
    
    def lemmatize_words(self, text):
        """Apply lemmatization to words"""
        words = text.split()
        lemmatized = [self.lemmatizer.lemmatize(word) for word in words]
        return ' '.join(lemmatized)
    
    def remove_repeated_chars(self, text):
        """Remove repeated characters (e.g., 'soooo' -> 'soo')"""
        pattern = r'(.)\1{2,}'
        return re.sub(pattern, r'\1\1', text)
    
    def preprocess_tweet(self, tweet, stem=True, lemmatize=False):
        """
        Complete preprocessing pipeline
        
        Args:
            tweet: Raw tweet text
            stem: Apply stemming
            lemmatize: Apply lemmatization (overrides stem if True)
        """
        original = tweet
        
        # Apply preprocessing steps in order
        tweet = self.remove_hyperlinks(tweet)
        tweet = self.remove_mentions(tweet)
        tweet = self.remove_hashtags(tweet, keep_text=True)
        tweet = self.convert_emojis(tweet)
        tweet = self.expand_abbreviations(tweet)
        tweet = self.to_lowercase(tweet)
        tweet = self.remove_punctuation(tweet)
        tweet = self.remove_repeated_chars(tweet)
        tweet = self.remove_stopwords(tweet)
        
        if lemmatize:
            tweet = self.lemmatize_words(tweet)
        elif stem:
            tweet = self.stem_words(tweet)
        
        return {
            'original': original,
            'cleaned': tweet,
            'stemmed': stem,
            'lemmatized': lemmatize,
            'word_count': len(tweet.split()),
            'original_word_count': len(original.split())
        }
    
    def batch_preprocess(self, tweets, stem=True, lemmatize=False):
        """Preprocess multiple tweets"""
        results = []
        for tweet in tweets:
            processed = self.preprocess_tweet(tweet, stem, lemmatize)
            results.append(processed)
        return pd.DataFrame(results)
    
    def visualize_preprocessing(self, tweet):
        """Visualize the preprocessing steps"""
        steps = {
            'Original': tweet,
            'Remove URLs': self.remove_hyperlinks(tweet),
            'Remove @mentions': self.remove_mentions(tweet),
            'Remove #': self.remove_hashtags(tweet),
            'Convert Emojis': self.convert_emojis(tweet),
            'Expand Abbreviations': self.expand_abbreviations(tweet),
            'Lowercase': self.to_lowercase(tweet),
            'Remove Punctuation': self.remove_punctuation(tweet),
            'Remove Stopwords': self.remove_stopwords(tweet),
            'Stemming': self.stem_words(tweet)
        }
        
        fig, axes = plt.subplots(5, 2, figsize=(15, 20))
        axes = axes.ravel()
        
        for idx, (step_name, step_text) in enumerate(steps.items()):
            axes[idx].text(0.1, 0.5, f"{step_name}:\n{step_text[:200]}", 
                          fontsize=10, verticalalignment='center')
            axes[idx].axis('off')
            axes[idx].set_title(f"Step {idx+1}: {step_name}", fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('preprocessing_steps.png', dpi=100, bbox_inches='tight')
        plt.show()
        
        return steps
    
    def analyze_word_frequency_changes(self, original_tweets, cleaned_tweets):
        """Compare word frequencies before and after preprocessing"""
        # Tokenize
        original_words = ' '.join(original_tweets).split()
        cleaned_words = ' '.join(cleaned_tweets).split()
        
        # Get top words
        original_top = Counter(original_words).most_common(15)
        cleaned_top = Counter(cleaned_words).most_common(15)
        
        # Create comparison dataframe
        comparison = pd.DataFrame({
            'Original Word': [word for word, count in original_top],
            'Original Count': [count for word, count in original_top],
            'Cleaned Word': [word for word, count in cleaned_top],
            'Cleaned Count': [count for word, count in cleaned_top]
        })
        
        # Visualize
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        words1, counts1 = zip(*original_top)
        ax1.barh(words1, counts1, color='skyblue')
        ax1.set_title('Top Words BEFORE Preprocessing')
        ax1.set_xlabel('Frequency')
        
        words2, counts2 = zip(*cleaned_top)
        ax2.barh(words2, counts2, color='lightgreen')
        ax2.set_title('Top Words AFTER Preprocessing')
        ax2.set_xlabel('Frequency')
        
        plt.tight_layout()
        plt.savefig('word_frequency_comparison.png', dpi=100, bbox_inches='tight')
        plt.show()
        
        return comparison
    
    def analyze_with_ollama(self, original_tweet, cleaned_tweet):
        """Use Ollama to analyze preprocessing impact"""
        prompt = f"""Compare these two versions of the same tweet and explain how preprocessing improved it for sentiment analysis:

Original: "{original_tweet}"

Preprocessed: "{cleaned_tweet}"

Explain the key changes and why they help:"""
        
        try:
            response = ollama.chat(model='llama3.2:1b', messages=[
                {'role': 'user', 'content': prompt}
            ])
            return response['message']['content']
        except:
            return "Ollama analysis unavailable"

# Sample tweets dataset
def get_sample_tweets():
    """Get sample tweets for preprocessing demonstration"""
    tweets = [
        "I LOVE this product! It's amazing!!! #happy #blessed",
        "This is terrible :( worst purchase ever @company",
        "OMG! Can't believe how good this is lol https://t.co/example",
        "Not sure about this... maybe it's okay? idk",
        "THANK YOU so much!!!!! You're the best @friend",
        "This is soooo boring, I can't even...",
        "🎉🎊 Just got my new phone! So excited! #technology",
        "Waste of money tbh, very disappointed 😢😢😢",
        "Excellent quality! Highly recommend 👍👍👍",
        "What is going on here??? This makes no sense @support"
    ]
    return tweets

def main():
    print("=" * 70)
    print("TWEET PREPROCESSING PIPELINE FOR SENTIMENT ANALYSIS")
    print("=" * 70)
    
    # Initialize preprocessor
    preprocessor = TweetPreprocessor()
    
    # Load sample tweets
    print("\n1. Loading sample tweets...")
    tweets = get_sample_tweets()
    print(f"   Loaded {len(tweets)} tweets\n")
    
    # Display original tweets
    print("2. ORIGINAL TWEETS:")
    for i, tweet in enumerate(tweets, 1):
        print(f"   {i}. {tweet}")
    
    # Preprocess all tweets
    print("\n3. PREPROCESSING TWEETS...")
    results_df = preprocessor.batch_preprocess(tweets, stem=True)
    
    # Display cleaned tweets
    print("\n4. CLEANED TWEETS (After preprocessing):")
    for i, row in results_df.iterrows():
        print(f"   {i+1}. {row['cleaned']}")
        print(f"      Words: {row['original_word_count']} → {row['word_count']} (removed {row['original_word_count'] - row['word_count']} words)")
    
    # Statistics
    print("\n5. PREPROCESSING STATISTICS:")
    print(f"   Average word reduction: {results_df['original_word_count'].mean() - results_df['word_count'].mean():.1f} words per tweet")
    print(f"   Total unique words before: {len(' '.join(tweets).split())}")
    print(f"   Total unique words after: {len(' '.join(results_df['cleaned']))}")
    
    # Visualize preprocessing steps for a sample tweet
    print("\n6. VISUALIZING PREPROCESSING STEPS...")
    sample_tweet = tweets[0]
    print(f"\n   Sample tweet: {sample_tweet}")
    steps = preprocessor.visualize_preprocessing(sample_tweet)
    print("   ✓ Saved: preprocessing_steps.png")
    
    # Compare word frequencies
    print("\n7. COMPARING WORD FREQUENCIES...")
    comparison = preprocessor.analyze_word_frequency_changes(tweets, results_df['cleaned'])
    print("   ✓ Saved: word_frequency_comparison.png")
    
    # Show top changes
    print("\n   Top 5 words removed:")
    all_original_words = ' '.join(tweets).split()
    all_cleaned_words = ' '.join(results_df['cleaned']).split()
    removed_words = set(all_original_words) - set(all_cleaned_words)
    for word in list(removed_words)[:5]:
        print(f"   - '{word}'")
    
    # Ollama analysis
    print("\n8. AI ANALYSIS WITH OLLAMA:")
    sample_original = tweets[2]
    sample_cleaned = results_df.loc[2, 'cleaned']
    
    print(f"\n   Analyzing tweet: {sample_original}")
    analysis = preprocessor.analyze_with_ollama(sample_original, sample_cleaned)
    print(f"\n   {analysis[:300]}...")
    
    # Export results
    print("\n9. EXPORTING RESULTS...")
    results_df.to_csv('preprocessed_tweets.csv', index=False)
    print("   ✓ Saved: preprocessed_tweets.csv")
    
    # Save preprocessing steps summary
    summary = {
        'total_tweets': len(tweets),
        'average_word_reduction': float(results_df['original_word_count'].mean() - results_df['word_count'].mean()),
        'total_unique_words_before': len(set(' '.join(tweets).split())),
        'total_unique_words_after': len(set(' '.join(results_df['cleaned']))),
        'preprocessing_steps': [
            'remove_hyperlinks',
            'remove_mentions', 
            'remove_hashtags',
            'convert_emojis',
            'expand_abbreviations',
            'to_lowercase',
            'remove_punctuation',
            'remove_stopwords',
            'stemming'
        ]
    }
    
    with open('preprocessing_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print("   ✓ Saved: preprocessing_summary.json")
    
    print("\n" + "=" * 70)
    print("✅ PREPROCESSING PIPELINE COMPLETE!")
    print("=" * 70)
    print("\nGenerated files:")
    print("  📊 preprocessing_steps.png - Step-by-step visualization")
    print("  📊 word_frequency_comparison.png - Before/after comparison")
    print("  📁 preprocessed_tweets.csv - Cleaned tweet dataset")
    print("  📁 preprocessing_summary.json - Statistics summary")

if __name__ == "__main__":
    main()