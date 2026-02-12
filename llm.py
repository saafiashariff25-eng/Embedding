import pandas as pd
import numpy as np
import re
import string

import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from wordcloud import WordCloud

import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
df = pd.read_csv("Twitter_Data.csv")  # adjust path if needed
df.head()

df.info()
df.isnull().sum()


df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_tweet(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)      # remove URLs
    text = re.sub(r"@\w+", "", text)                # remove mentions
    text = re.sub(r"#\w+", "", text)                # remove hashtags
    text = re.sub(r"\d+", "", text)                 # remove numbers
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) 
              for word in tokens if word not in stop_words and len(word) > 2]
    
    return " ".join(tokens)
df['clean_text'] = df['text'].apply(clean_tweet)
df[['text', 'clean_text']].head()
sentiment_map = {
    'negative': 0,
    'neutral': 1,
    'positive': 2
}

df['sentiment_label'] = df['sentiment'].map(sentiment_map)
df.head()
plt.figure(figsize=(6,4))
sns.countplot(x='sentiment', data=df)
plt.title("Sentiment Distribution")
plt.show()
df['text_length'] = df['clean_text'].apply(len)

plt.figure(figsize=(6,4))
sns.histplot(df['text_length'], bins=30, kde=True)
plt.title("Distribution of Tweet Lengths")
plt.show()
positive_words = " ".join(df[df['sentiment']=='positive']['clean_text'])

wordcloud = WordCloud(width=800, height=400, background_color='white').generate(positive_words)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title("Positive Sentiment Word Cloud")
plt.show()
