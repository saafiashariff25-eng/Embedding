import os
import re
import string
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from wordcloud import WordCloud
import nltk


def ensure_nltk():
    # prefer a local nltk_data folder inside the project to avoid permission issues
    local_nltk = os.path.join(os.getcwd(), '.nltk_data')
    os.makedirs(local_nltk, exist_ok=True)
    if local_nltk not in nltk.data.path:
        nltk.data.path.insert(0, local_nltk)

    try:
        stopwords.words('english')
        word_tokenize("test")
    except Exception:
        try:
            nltk.download('punkt', download_dir=local_nltk)
            nltk.download('stopwords', download_dir=local_nltk)
            nltk.download('wordnet', download_dir=local_nltk)
        except Exception as e:
            print('Warning: NLTK download failed:', e)
            print('Proceeding; a small fallback stopword list will be used when needed.')


def clean_tweet(text):
    # try to load NLTK stopwords; if unavailable, use a small fallback set
    try:
        stop_words = set(stopwords.words('english'))
    except Exception:
        stop_words = set(["the", "and", "for", "are", "but", "not", "you", "this", "that", "with", "was", "have", "has"]) 
    lemmatizer = WordNetLemmatizer()

    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans('', '', string.punctuation))

    # prefer NLTK tokenizer when available, otherwise fallback to simple regex tokenization
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = re.findall(r"\w+", text)

    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2]
    return " ".join(tokens)


def load_data():
    csv_path = os.path.join(os.getcwd(), "Twitter_Data.csv")
    if os.path.exists(csv_path):
        print(f"Loading dataset from {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        print("No Twitter_Data.csv found — creating a small sample dataset.")
        sample = {
            'text': [
                "I love this product! It's amazing and works great.",
                "This is terrible, I'm very disappointed.",
                "It's okay, nothing special.",
                "Best purchase ever, highly recommend!",
                "Worst experience, will not buy again."],
            'sentiment': ['positive', 'negative', 'neutral', 'positive', 'negative']
        }
        df = pd.DataFrame(sample)
    return df


def main():
    ensure_nltk()
    df = load_data()

    # Basic cleaning / handling
    df.dropna(subset=['text'], inplace=True)
    df.drop_duplicates(inplace=True)

    df['clean_text'] = df['text'].apply(clean_tweet)

    # Encode sentiment labels if present
    if 'sentiment' in df.columns:
        sentiment_map = {'negative': 0, 'neutral': 1, 'positive': 2}
        df['sentiment_label'] = df['sentiment'].map(sentiment_map)

    out_dir = os.path.join(os.getcwd(), 'outputs')
    os.makedirs(out_dir, exist_ok=True)

    # Sentiment distribution
    if 'sentiment' in df.columns:
        plt.figure(figsize=(6,4))
        sns.countplot(x='sentiment', data=df)
        plt.title('Sentiment Distribution')
        plt.tight_layout()
        out_path = os.path.join(out_dir, 'sentiment_distribution.png')
        plt.savefig(out_path)
        plt.close()
        print(f"Saved sentiment distribution plot to {out_path}")

    # Tweet length analysis (use word counts rather than character counts)
    df['text_length'] = df['clean_text'].apply(lambda s: 0 if not isinstance(s, str) or not s.strip() else len(s.split()))
    plt.figure(figsize=(6,4))
    sns.histplot(df['text_length'], bins=30, kde=True)
    plt.title('Distribution of Tweet Lengths')
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'tweet_length_distribution.png')
    plt.savefig(out_path)
    plt.close()
    print(f"Saved tweet length plot to {out_path}")

    # Word cloud for positive sentiment
    if 'sentiment' in df.columns and 'clean_text' in df.columns:
        positive_words = " ".join(df[df['sentiment']=='positive']['clean_text'])
        if positive_words.strip():
            wordcloud = WordCloud(width=800, height=400, background_color='white').generate(positive_words)
            plt.figure(figsize=(10,5))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis('off')
            plt.title('Positive Sentiment Word Cloud')
            plt.tight_layout()
            out_path = os.path.join(out_dir, 'positive_wordcloud.png')
            plt.savefig(out_path)
            plt.close()
            print(f"Saved positive word cloud to {out_path}")
        else:
            print("No positive sentiment text available for word cloud.")

    # Summary
    print('\nDataframe head:')
    print(df.head().to_string(index=False))
    print('\nBasic info:')
    print(df.describe(include='all'))


if __name__ == '__main__':
    main()
