# app.py
from flask import Flask, request, jsonify
from model import load_sentiment_model, predict_sentiment
import json
import logging

# Set up basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Application Initialization ---
app = Flask(__name__)

# Load the model immediately when the application starts
# This ensures the model is ready when the first request comes in, 
# preventing slow first predictions.
with app.app_context():
    load_sentiment_model()
    
# --- Routes ---

@app.route('/', methods=['GET'])
def welcome():
    """Returns a simple welcome message and instructions."""
    # This is the required '/' route
    return jsonify({
        "message": "Welcome to the Sentiment Analysis Service!",
        "version": "1.0",
        "instructions": "Send a POST request to /predict with a JSON body containing a 'text' field to analyze sentiment."
    }), 200

@app.route('/predict', methods=['POST'])
def predict():
    """
    Accepts text input via JSON and returns sentiment prediction.
    Request body format: {"text": "Your text goes here."}
    """
    try:
        # 1. Parse JSON data from the request
        data = request.get_json()
        
        if not data or 'text' not in data:
            logger.warning("Received request with missing or invalid JSON body.")
            return jsonify({"error": "Invalid request. Please provide a JSON body with a 'text' field."}), 400
        
        text_to_analyze = data['text']
        logger.info(f"Received text for analysis: '{text_to_analyze[:50]}...'")
        
        # 2. Call the sentiment prediction function from model.py
        prediction_result = predict_sentiment(text_to_analyze)
        
        # 3. Handle model loading errors gracefully
        if "error" in prediction_result:
            logger.error(f"Prediction failed: {prediction_result['error']}")
            return jsonify({"error": "Service Unavailable. Model failed to load."}), 503

        # 4. Return the prediction result
        return jsonify(prediction_result), 200
        
    except Exception as e:
        logger.error(f"Unhandled error during prediction: {e}", exc_info=True)
        return jsonify({"error": "Internal Server Error", "details": str(e)}), 500

if __name__ == '__main__':
    # Run the Flask application
    logger.info("Starting Flask application...")
    # Setting debug=False for production readiness, even locally
    app.run(host='0.0.0.0', port=5000, debug=False)
