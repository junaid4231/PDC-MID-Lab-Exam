import pandas as pd
import time
import string
from collections import Counter
import csv
import os

# Create output directory
os.makedirs('sample_output', exist_ok=True)

# Load stopwords
STOPWORDS = set([
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", 
    "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 
    'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 
    'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 
    'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 
    'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 
    'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 
    'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 
    'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 
    'there', 'when', 'where', 'why', 'how', 'all', 'both', 'each', 'few', 'more', 'most', 
    'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 
    'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 
    'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', 
    "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 
    'haven', "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 
    'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 
    'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't", 'br'
])

def clean_text(text):
    """Clean text by lowercasing, removing punctuation and stopwords"""
    # Lowercase
    text = text.lower()
    # Remove HTML tags if present
    text = text.replace('<br />', ' ')
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Tokenize and filter stopwords
    words = [word for word in text.split() if word and word not in STOPWORDS]
    return words

def main():
    print("Starting Sequential Text Analysis...")
    start_time = time.perf_counter()
    
    # Load dataset
    print("Loading dataset...")
    df = pd.read_csv('Dataset.csv', nrows=20000)
    
    # Use the review column (adjust column name if needed)
    review_column = 'review'  # Change to match your CSV column name
    
    print(f"Loaded {len(df)} reviews")
    
    # Process all reviews
    all_words = []
    for idx, row in df.iterrows():
        text = str(row[review_column])
        words = clean_text(text)
        all_words.extend(words)
    
    # Count word frequencies
    word_counter = Counter(all_words)
    top_20 = word_counter.most_common(20)
    
    # Calculate time
    end_time = time.perf_counter()
    total_time = end_time - start_time
    
    # Write to CSV
    with open('sample_output/seq_output.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Word', 'Frequency'])
        for word, freq in top_20:
            writer.writerow([word, freq])
    
    # Print results
    print(f"\nProcessed {len(df)} reviews in {total_time:.1f} seconds.")
    print(f"\nTop 20 words:")
    for word, freq in top_20:
        print(f"  {word}: {freq}")
    
    print(f"\nTotal unique words: {len(word_counter)}")
    print(f"Results written to sample_output/seq_output.csv")

if __name__ == "__main__":
    main()