import numpy as np
import joblib
from flask import Flask, request, jsonify

# 1. Initialize the Flask App
# This creates the web application
app = Flask(__name__)

# 2. Load your saved model bundle
# This loads the .joblib file from your folder
try:
    model_bundle = joblib.load('crop_yield_model_bundle.joblib')
except FileNotFoundError:
    print("Error: 'crop_yield_model_bundle.joblib' not found. Make sure the file is in the same folder as app.py.")
    model_bundle = None # Set to None to avoid further errors

# 3. This is YOUR optimization function, copied exactly
def optimize_with_formula(X_current, target_percents, costs, base_yield=500, threshold=200, lr=0.5):
    """
    Custom optimizer using a linear pseudo-formula for yield.
    """
    results = {}

    for perc in target_percents:
        target_yield = base_yield * (1 + perc)
        # Make sure X_temp is a list of numbers
        X_temp = [float(i) for i in X_current[:4].copy()]
        step = 0
        max_steps = 10000

        while step < max_steps:
            N, P, K, Land = X_temp
            predicted_yield = base_yield + 0.3*N + 0.2*P + 0.25*K + 0.01*Land

            if predicted_yield >= target_yield:
                results[str(int(perc*100))] = {
                    'N': N,
                    'P': P,
                    'K': K,
                    'Land': Land,
                    'Total Cost': N*costs['N'] + P*costs['P'] + K*costs['K'] + Land*costs['Land']
                }
                break

            X_temp[0] += lr
            X_temp[1] += lr
            X_temp[2] += lr

            if any(x >= threshold for x in X_temp[:3]):
                X_temp[3] += lr * 0.5

            X_temp[:4] = np.minimum(X_temp[:4], threshold)
            step += 1

        if step >= max_steps:
            results[str(int(perc*100))] = "Not achievable within thresholds"

    return results

# 4. Define the API endpoint that will receive requests
# This function will run when someone sends data to your URL
@app.route('/optimize', methods=['POST'])
def optimize():
    if model_bundle is None:
        return jsonify({"error": "Model is not loaded. Check server logs."}), 500

    # Get the JSON data sent by the user
    data = request.get_json()

    # Extract the inputs from the JSON
    x_current = data['current_inputs']
    target_percents = data['target_percents']
    costs = data['costs']

    # Run your optimization function with the provided inputs
    results = optimize_with_formula(x_current, target_percents, costs)

    # Return the final results back to the user as JSON
    return jsonify(results)

# A simple route to check if the server is running
@app.route('/', methods=['GET'])
def index():
    return "Crop Yield Optimizer API is running!"