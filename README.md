# Customer Review Sentiment Analysis

A comprehensive AI/ML-powered web application that automatically classifies customer reviews as **Positive**, **Negative**, or **Neutral** sentiment using advanced natural language processing techniques.

## 🚀 Features

- **Single Review Analysis**: Analyze individual customer reviews with detailed confidence scores
- **Batch Processing**: Upload CSV files to analyze multiple reviews at once
- **Modern UI**: Beautiful, user-friendly Streamlit interface
- **Advanced ML Model**: Uses Sentence Transformers (all-MiniLM-L6-v2) for semantic understanding
- **Real-time Results**: Instant sentiment classification with confidence metrics
- **Export Results**: Download analysis results as CSV files

## 📋 Prerequisites

Before you begin, ensure you have the following installed:

- Python 3.8 or higher
- pip (Python package manager)

## 🔧 Installation

1. **Clone or navigate to the project directory**
   ```bash
   cd "Sentiment Analysis"
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install required packages**
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Training the Model

Before running the application, you need to train the model using your dataset:

1. **Ensure you have the dataset** (`Reviews.csv`) in the project directory
   - The CSV should have columns: `Score` (ratings 1-5) and `Text` (review text)

2. **Train the model**
   ```bash
   python Model.py
   ```

   This will:
   - Load and preprocess the data
   - Map ratings to sentiments (1-2: Negative, 3: Neutral, 4-5: Positive)
   - Create embeddings using Sentence Transformers
   - Train a Logistic Regression classifier
   - Save the trained models (`semantic_sentiment_model.pkl` and `sentence_transformer.pkl`)

## 🎯 Running the Application

Once the models are trained, run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

## 💻 Usage

### Single Review Analysis

1. Enter or paste a customer review in the text area
2. Click "Analyze Sentiment"
3. View the classification result and confidence scores

**Example Reviews:**
- Positive: "This product is amazing! I love it. Highly recommended!"
- Negative: "Terrible quality. Waste of money. Very disappointed."
- Neutral: "The product is okay. Nothing special, but it works."

### Batch Processing

1. Prepare a CSV file with customer reviews
   - Ensure the file has a column named: `Text`, `text`, `Review`, `review`, `review_text`, or `Review_Text`
2. Click "Upload a CSV file with reviews" in the sidebar
3. Select your CSV file
4. Check "Analyze all reviews in batch"
5. Click "Analyze Sentiment"
6. View results and download as CSV

## 📁 Project Structure

```
Sentiment Analysis/
│
├── app.py                          # Main Streamlit application
├── Model.py                        # Model training script
├── requirements.txt                # Python dependencies
├── README.md                       # This file
│
├── Reviews.csv                     # Dataset (not included in repo)
├── semantic_sentiment_model.pkl    # Trained classifier (generated)
└── sentence_transformer.pkl        # Sentence transformer model (generated)
```

## 🧠 Model Architecture

- **Embedding Model**: Sentence Transformer (`all-MiniLM-L6-v2`)
  - Converts text to 384-dimensional semantic embeddings
  - Captures contextual meaning and relationships

- **Classifier**: Logistic Regression
  - Trained on semantic embeddings
  - Outputs probabilities for each sentiment class

- **Sentiment Mapping**:
  - Rating 1-2 → Negative
  - Rating 3 → Neutral
  - Rating 4-5 → Positive

## 🎓 Learning Objectives

This project demonstrates:

1. **Data Preprocessing**: Text cleaning and sentiment labeling
2. **Feature Engineering**: Using semantic embeddings instead of bag-of-words
3. **Model Training**: Training classification models on text data
4. **Model Deployment**: Building interactive web applications
5. **End-to-End ML Pipeline**: From data to deployment

## 🔍 Technical Stack

- **Frontend**: Streamlit
- **ML Framework**: Scikit-learn
- **NLP**: Sentence Transformers
- **Data Processing**: Pandas, NumPy
- **Language**: Python 3.8+

## 📝 Notes

- The model is trained on a sample of 30,000 reviews for faster training
- First run may take longer as Sentence Transformers downloads the pre-trained model
- For production use, consider training on the full dataset and tuning hyperparameters

## 🤝 Contributing

This is an educational project. Feel free to:
- Experiment with different models
- Improve the UI/UX
- Add new features (visualizations, model comparison, etc.)
- Optimize the code

## 📄 License

This project is for educational purposes.

## 👥 Credits

Developed for undergraduate AI/ML coursework focusing on end-to-end application development.

---

**Happy Analyzing! 😊**

