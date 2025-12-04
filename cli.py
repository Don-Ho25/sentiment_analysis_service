# cli.py
import requests
import json
import sys
from time import sleep

# The URL of the local Flask application
SERVICE_URL = "http://127.0.0.1:5000/predict"
HEALTH_URL = "http://127.0.0.1:5000/"

def check_service_health():
    """Checks if the Flask service is running by hitting the root URL."""
    try:
        # A quick, non-data-intensive request
        requests.get(HEALTH_URL, timeout=5) 
        return True
    except requests.exceptions.ConnectionError:
        return False

def test_prediction(text: str):
    """Sends a POST request to the /predict endpoint and displays the sentiment result."""
    print("--------------------------------------------------")
    print(f"-> Analyzing: '{text}'")
    
    # Check if the service is running
    if not check_service_health():
        print("\n** ERROR: Could not connect to the service. **")
        print("Please ensure the Flask application is running (run 'python app.py' in a separate terminal).")
        return

    # Prepare the data payload required by the /predict endpoint
    payload = {"text": text}
    
    try:
        # Send the POST request
        # Set a long timeout for the first run, as the model may download/load slowly
        response = requests.post(SERVICE_URL, json=payload, timeout=30)
        
        # Check for success
        if response.status_code == 200:
            print("\n** Prediction Result (200 OK) **")
            # Pretty-print the JSON response
            print(json.dumps(response.json(), indent=4))
        else:
            print(f"\n** ERROR: Received Status Code {response.status_code} **")
            print(response.text)
            
    except requests.exceptions.Timeout:
        print("\n** ERROR: Request timed out. The model may be taking a long time to load or run. **")
    except Exception as e:
        print(f"\n** An unexpected error occurred: {e} **")
    finally:
        print("--------------------------------------------------")


if __name__ == '__main__':
    # If text is provided via command line, use it
    if len(sys.argv) > 1:
        # Join all arguments into a single string for analysis
        input_text = " ".join(sys.argv[1:])
        test_prediction(input_text)
    else:
        # Run default tests if no argument is provided
        print("\n** Running Default Tests **")
        
        test_prediction("This setup process was frustrating and confusing.")
        sleep(1)
        test_prediction("I am so impressed with how clean the final code looks.")
        sleep(1)
        test_prediction("The weather forecast predicts rain tomorrow.")
        
        print("\nUsage: python cli.py \"Your custom text here\"")
