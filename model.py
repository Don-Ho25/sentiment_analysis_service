# model.py
from transformers import pipeline

# Global variable to hold the loaded pipeline
sentiment_pipeline = None

def load_sentiment_model():
    """
    Loads the pre-trained sentiment analysis model using the Hugging Face pipeline.
    This function is designed to be called once when the application starts 
    (typically in app.py's initialization block).
    """
    global sentiment_pipeline
    
    # Return the already loaded model if it exists
    if sentiment_pipeline is not None:
        return sentiment_pipeline

    print("--- ⚙️ Initializing Hugging Face Sentiment Analysis Pipeline... ---")
    try:
        # We use a standard, well-performing sentiment model
        sentiment_pipeline = pipeline(
            "sentiment-analysis", 
            model="distilbert-base-uncased-finetuned-sst-2-english"
        )
        print("--- ✅ Model loaded successfully. ---")
    except Exception as e:
        print(f"--- ❌ ERROR loading model: {e} ---")
        # Set to None if loading fails so app.py can return a 503 error
        sentiment_pipeline = None 

    return sentiment_pipeline

def predict_sentiment(text: str) -> dict:
    """
    Preprocesses input text and performs sentiment prediction using the loaded model.
    
    Args:
        text: The string to analyze.
        
    Returns:
        A dictionary containing the prediction result (label and score).
    """
    # Ensure the model is loaded before predicting
    model = load_sentiment_model()
    if model is None:
        return {"error": "Sentiment model failed to load. Cannot perform analysis."}

    # The Hugging Face pipeline handles tokenization, prediction, and post-processing
    # It returns a list of dictionaries, e.g., [{'label': 'POSITIVE', 'score': 0.999}]
    results = model(text)
    
    # Format the result for the API
    if results and isinstance(results, list) and len(results) > 0:
        prediction = results[0]
        return {
            "text": text,
            "sentiment": prediction.get('label', 'UNKNOWN').upper(),
            "confidence_score": prediction.get('score', 0.0)
        }
    
    # Fallback for unexpected results
    return {"text": text, "sentiment": "ERROR", "confidence_score": 0.0}

if __name__ == '__main__':
    # Simple test when run directly
    load_sentiment_model()
    test_text = "This is a truly magnificent project and I love it."
    result = predict_sentiment(test_text)
    print(f"Test Result for '{test_text}':\n{result}")

