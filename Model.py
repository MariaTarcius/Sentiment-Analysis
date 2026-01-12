"""
Model Training Script for Sentiment Analysis
Trains a sentiment classifier using Sentence Transformers and Logistic Regression
"""

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os

def map_sentiment(score):
    """
    Map numeric score to sentiment label
    Args:
        score: Numeric rating (1-5)
    Returns:
        Sentiment label: 'negative', 'neutral', or 'positive'
    """
    if score <= 2:
        return "negative"
    elif score == 3:
        return "neutral"
    else:
        return "positive"

def main():
    """Main function to train the sentiment analysis model"""
    
    print("=" * 60)
    print("Sentiment Analysis Model Training")
    print("=" * 60)
    
    # Load data
    if not os.path.exists("Reviews.csv"):
        print("Error: Reviews.csv not found!")
        return
    
    print("\n[1/5] Loading data...")
    df = pd.read_csv("Reviews.csv")
    print(f"Loaded {len(df)} reviews")
    print("\n[2/5] Preprocessing data...")
    df['sentiment'] = df['Score'].apply(map_sentiment)
    df = df[['Text', 'sentiment']]
    df.rename(columns={'Text': 'review_text'}, inplace=True)
    df = df.dropna()
    
    if len(df) > 30000:
        df = df.sample(30000, random_state=42)
        print(f"Sampled {len(df)} reviews for training")

    print("\nSentiment distribution:")
    print(df['sentiment'].value_counts())
    
   
    print("\n[3/5] Creating embeddings using Sentence Transformer...")
    model_embed = SentenceTransformer('all-MiniLM-L6-v2')
    print("Encoding text to embeddings (this may take a few minutes)...")
    embeddings = model_embed.encode(df['review_text'].tolist(), show_progress_bar=True)
    print(f"Created embeddings of shape: {embeddings.shape}")
    
    
    print("\n[4/5] Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, df['sentiment'], test_size=0.2, random_state=42
    )
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    
    print("\n[5/5] Training Logistic Regression classifier...")
    classifier = LogisticRegression(max_iter=1000, random_state=42)
    classifier.fit(X_train, y_train)
    
   
    print("\nEvaluating model...")
    y_pred = classifier.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n{'=' * 60}")
    print(f"Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"{'=' * 60}")
    
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    
    print("\nSaving models...")
    with open("semantic_sentiment_model.pkl", "wb") as f:
        pickle.dump(classifier, f)
    print("✓ Saved semantic_sentiment_model.pkl")
    
    with open("sentence_transformer.pkl", "wb") as f:
        pickle.dump(model_embed, f)
    print("✓ Saved sentence_transformer.pkl")
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
