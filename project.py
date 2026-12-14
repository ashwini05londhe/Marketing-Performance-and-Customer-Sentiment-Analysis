import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import pyodbc
from nltk.sentiment.vader import SentimentIntensityAnalyzer

nltk.download('vader_lexicon')

def fetch_data_from_sql():
    conn = pyodbc.connect(
        Driver='{ODBC Driver 17 for SQL Server}',
        Server=r'DESKTOP-NG6SQTF\SQLEXPRESS',
        Database='PortfolioProject_MarketingAnalytics',
        Trusted_Connection='yes'
    )
    query = 'SELECT reviewid, customerid, productid, reviewdate, rating, reviewtext FROM customer_reviews'
    df = pd.read_sql(query, conn)
    conn.close()
    return df

customer_reviews_df = fetch_data_from_sql()

sia = SentimentIntensityAnalyzer()

def calculate_sentiment(review):
    if pd.isna(review):
        
        return 0.0
    sentiment = sia.polarity_scores(str(review))
    return sentiment['compound']

def categorize_sentiment(score, rating):
    if score > 0.05:
        if rating >= 4:
            return 'Positive'
        elif rating == 3:
            return 'mixed positive'
        else:
            return 'mixed negtive'
    elif score < -0.05:
        if rating <= 2:
            return 'Negative'
        elif rating == 3:
            return 'mixed positive'
        else:
            return 'mixed negtive'
    else:
        if rating >= 4:
            return 'Positive'
        elif rating <= 2:
            return 'Negative'
        else:
            return 'Neutral'

def sentiment_bucket(score):
    if score >= 0.5:
        return "0.5 to 1.0"
    elif 0.0 <= score < 0.5:
        return '0.0 to 0.49'
    elif -0.5 <= score < 0.0:
        return '-0.49 to 0.0'
    else:
        return '-1.0 to -0.5'

customer_reviews_df['SentimentScore'] = customer_reviews_df['reviewtext'].apply(calculate_sentiment)
customer_reviews_df['SentimentCategory'] = customer_reviews_df.apply(
    lambda row: categorize_sentiment(row['SentimentScore'], row['rating']), axis=1
)
customer_reviews_df['SentimentBucket'] = customer_reviews_df['SentimentScore'].apply(sentiment_bucket)

print(customer_reviews_df.head())
customer_reviews_df.to_csv('fact_customer_reviews_with_sentiment.csv', index=False)

negative_reviews = customer_reviews_df[
    customer_reviews_df['SentimentScore'] <= -0.05
].copy()

keywords = ['price', 'quality', 'delivery',
            'service', 'packaging', 'return']

for word in keywords:
    count = negative_reviews['reviewtext'].str.contains(
        word, case=False, na=False, regex=False
    ).sum()

    print(word, count)

    sentiment_summary = customer_reviews_df.groupby(
    'SentimentCategory'
).agg(
    Total_Reviews=('reviewid', 'count'),
    Average_Rating=('rating', 'mean'),
    Average_Sentiment=('SentimentScore', 'mean')
).round(2)

print(sentiment_summary)

mismatch = customer_reviews_df[
    (
        (customer_reviews_df['SentimentScore'] >= 0.05) &
        (customer_reviews_df['rating'] <= 2)
    ) |
    (
        (customer_reviews_df['SentimentScore'] <= -0.05) &
        (customer_reviews_df['rating'] >= 4)
    )
]

print(mismatch[['reviewtext', 'rating', 'SentimentScore']])

