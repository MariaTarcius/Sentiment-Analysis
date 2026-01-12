import streamlit as st
import pickle
import pandas as pd
from sentence_transformers import SentenceTransformer
import time

# Page configuration
st.set_page_config(
    page_title="Sentiment Analysis App",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        padding: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-size: 1.1rem;
        padding: 0.5rem 1rem;
        border-radius: 5px;
    }
    .stButton>button:hover {
        background-color: #1565a0;
    }
    .sentiment-positive {
        padding: 1rem;
        border-radius: 10px;
        background-color: #d4edda;
        border-left: 5px solid #28a745;
    }
    .sentiment-negative {
        padding: 1rem;
        border-radius: 10px;
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
    }
    .sentiment-neutral {
        padding: 1rem;
        border-radius: 10px;
        background-color: #d1ecf1;
        border-left: 5px solid #17a2b8;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    """Load the trained models with caching"""
    try:
        # Load the sentence transformer model
        transformer = pickle.load(open("sentence_transformer.pkl", "rb"))
        # Load the sentiment classifier
        classifier = pickle.load(open("semantic_sentiment_model.pkl", "rb"))
        return transformer, classifier
    except FileNotFoundError as e:
        st.error(f"Model file not found: {e}")
        st.info("Please run Model.py first to train the models.")
        return None, None
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

def predict_sentiment(text, transformer, classifier):
    """Predict sentiment for given text"""
    if not text or text.strip() == "":
        return None, None
    
    # Encode the text using sentence transformer
    embedding = transformer.encode([text])
    # Predict sentiment
    prediction = classifier.predict(embedding)[0]
    # Get prediction probabilities
    probabilities = classifier.predict_proba(embedding)[0]
    
    return prediction, probabilities

def get_sentiment_color(sentiment):
    """Get color and emoji for sentiment"""
    colors = {
        "positive": ("#28a745", "😊", "Positive"),
        "negative": ("#dc3545", "😞", "Negative"),
        "neutral": ("#17a2b8", "😐", "Neutral")
    }
    return colors.get(sentiment, ("#6c757d", "❓", "Unknown"))

# Sidebar
with st.sidebar:
    st.title("📊 Sentiment Analysis")
    st.markdown("---")
    st.markdown("""
    ### About
    This AI/ML-powered application analyzes customer reviews and classifies them as:
    - **Positive** 😊
    - **Negative** 😞
    - **Neutral** 😐
    
    ### How it works
    1. Enter or paste a customer review
    2. Click "Analyze Sentiment"
    3. View the classification and confidence scores
    
    ### Model Information
    - **Model Type**: Sentence Transformer (all-MiniLM-L6-v2)
    - **Classifier**: Logistic Regression
    - **Task**: Text Classification
    """)
    
    st.markdown("---")
    st.markdown("**Developed for:** Undergraduate AI/ML Project")

# Main content
st.markdown('<h1 class="main-header">🛒 Customer Review Sentiment Analysis</h1>', unsafe_allow_html=True)
st.markdown("### Analyze customer feedback using advanced AI/ML models")

st.markdown("---")

# Load models
transformer, classifier = load_models()

if transformer is None or classifier is None:
    st.stop()

# Input section
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📝 Enter Customer Review")
    review_text = st.text_area(
        "Review Text:",
        height=200,
        placeholder="Enter the customer review here...\n\nExample: 'This product is amazing! I love it. Highly recommended!'",
        help="Paste or type the customer review you want to analyze"
    )

with col2:
    st.subheader("📤 Upload CSV File")
    uploaded_file = st.file_uploader(
        "Upload a CSV file with reviews",
        type=['csv'],
        help="Upload a CSV file with a 'Text' or 'review' column"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ File uploaded successfully! ({len(df)} rows)")
            
            # Detect text column
            text_column = None
            for col in ['Text', 'text', 'Review', 'review', 'review_text', 'Review_Text']:
                if col in df.columns:
                    text_column = col
                    break
            
            if text_column:
                st.info(f"📋 Detected column: **{text_column}**")
                batch_analyze = st.checkbox("Analyze all reviews in batch")
            else:
                st.warning("⚠️ Could not detect text column. Please ensure your CSV has a 'Text' or 'review' column.")
                batch_analyze = False
        except Exception as e:
            st.error(f"Error reading file: {e}")
            batch_analyze = False
            text_column = None

st.markdown("---")

# Analysis section
if st.button("🔍 Analyze Sentiment", type="primary"):
    if uploaded_file is not None and batch_analyze and text_column:
        # Batch processing
        st.subheader("📊 Batch Analysis Results")
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        results = []
        total_reviews = len(df)
        
        for idx, row in df.iterrows():
            text = str(row[text_column])
            prediction, probabilities = predict_sentiment(text, transformer, classifier)
            
            if prediction:
                results.append({
                    'Review': text[:100] + "..." if len(text) > 100 else text,
                    'Sentiment': prediction,
                    'Confidence': max(probabilities) * 100
                })
            
            progress_bar.progress((idx + 1) / total_reviews)
            status_text.text(f"Processing review {idx + 1} of {total_reviews}")
        
        progress_bar.empty()
        status_text.empty()
        
        # Display results
        results_df = pd.DataFrame(results)
        st.dataframe(results_df, use_container_width=True)
        
        # Summary statistics
        st.subheader("📈 Summary Statistics")
        col1, col2, col3 = st.columns(3)
        
        sentiment_counts = results_df['Sentiment'].value_counts()
        
        with col1:
            positive_count = sentiment_counts.get('positive', 0)
            st.metric("Positive Reviews", positive_count, f"{positive_count/len(results)*100:.1f}%")
        
        with col2:
            negative_count = sentiment_counts.get('negative', 0)
            st.metric("Negative Reviews", negative_count, f"{negative_count/len(results)*100:.1f}%")
        
        with col3:
            neutral_count = sentiment_counts.get('neutral', 0)
            st.metric("Neutral Reviews", neutral_count, f"{neutral_count/len(results)*100:.1f}%")
        
        # Download results
        csv = results_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Results as CSV",
            data=csv,
            file_name="sentiment_analysis_results.csv",
            mime="text/csv"
        )
    
    elif review_text.strip():
        # Single review analysis
        with st.spinner("Analyzing sentiment..."):
            time.sleep(0.5)  # Small delay for better UX
            prediction, probabilities = predict_sentiment(review_text, transformer, classifier)
        
        if prediction:
            color, emoji, label = get_sentiment_color(prediction)
            confidence = max(probabilities) * 100
            
            st.markdown("---")
            st.subheader("🎯 Analysis Result")
            
            # Display sentiment with styling
            sentiment_classes = classifier.classes_
            prob_dict = {sentiment_classes[i]: probabilities[i] * 100 for i in range(len(sentiment_classes))}
            
            # Main result card
            if prediction == "positive":
                st.markdown(f'<div class="sentiment-positive"><h2>{emoji} {label} Sentiment</h2><p>Confidence: <strong>{confidence:.2f}%</strong></p></div>', unsafe_allow_html=True)
            elif prediction == "negative":
                st.markdown(f'<div class="sentiment-negative"><h2>{emoji} {label} Sentiment</h2><p>Confidence: <strong>{confidence:.2f}%</strong></p></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="sentiment-neutral"><h2>{emoji} {label} Sentiment</h2><p>Confidence: <strong>{confidence:.2f}%</strong></p></div>', unsafe_allow_html=True)
            
            # Confidence scores
            st.subheader("📊 Confidence Scores")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Positive", f"{prob_dict.get('positive', 0):.2f}%")
                st.progress(prob_dict.get('positive', 0) / 100)
            
            with col2:
                st.metric("Negative", f"{prob_dict.get('negative', 0):.2f}%")
                st.progress(prob_dict.get('negative', 0) / 100)
            
            with col3:
                st.metric("Neutral", f"{prob_dict.get('neutral', 0):.2f}%")
                st.progress(prob_dict.get('neutral', 0) / 100)
    else:
        st.warning("⚠️ Please enter a review or upload a CSV file with reviews to analyze.")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #6c757d; padding: 1rem;'>
        <p>Built with ❤️ using Streamlit | Powered by Sentence Transformers & Scikit-learn</p>
    </div>
    """,
    unsafe_allow_html=True
)

