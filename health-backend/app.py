from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_jwt_extended import JWTManager, create_access_token, jwt_required, get_jwt_identity
from werkzeug.security import generate_password_hash, check_password_hash

import pandas as pd
import numpy as np
import json
import os
import joblib

app = Flask(__name__)
CORS(app)

# JWT Setup
app.config['JWT_SECRET_KEY'] = 'your-super-secret-key'  # Change this before deploying
jwt = JWTManager(app)

# Load ML model and label encoder
model = joblib.load('model.pkl')  # Make sure this is trained on 16 features
label_encoder = joblib.load('label_encoder.pkl')

# User storage
USER_FILE = 'users.json'
if not os.path.exists(USER_FILE):
    with open(USER_FILE, 'w') as f:
        json.dump([], f)

def load_users():
    with open(USER_FILE, 'r') as f:
        return json.load(f)

def save_users(users):
    with open(USER_FILE, 'w') as f:
        json.dump(users, f)

# ---------------------------
# Registration Route
# ---------------------------
@app.route('/register', methods=['POST'])
def register():
    data = request.json
    name = data.get('name')
    email = data.get('email')
    password = data.get('password')
    gender = data.get('gender', '')

    if not (name and email and password):
        return jsonify({'error': 'All fields are required'}), 400

    users = load_users()
    if any(u['email'] == email for u in users):
        return jsonify({'error': 'Email already exists'}), 409

    hashed_password = generate_password_hash(password)
    users.append({
        'name': name,
        'email': email,
        'password': hashed_password,
        'gender': gender
    })
    save_users(users)
    return jsonify({'message': 'User registered successfully'}), 201

# ---------------------------
# Login Route
# ---------------------------
@app.route('/login', methods=['POST'])
def login():
    data = request.json
    email = data.get('email')
    password = data.get('password')

    users = load_users()
    user = next((u for u in users if u['email'] == email), None)

    if not user or not check_password_hash(user['password'], password):
        return jsonify({'error': 'Invalid credentials'}), 401

    token = create_access_token(identity=user['email'])
    return jsonify({
        'message': 'Login successful',
        'token': token,
        'user': {'name': user['name'], 'email': user['email']}
    }), 200

# ---------------------------
# Predict Route (Protected)
# ---------------------------
@app.route('/predict', methods=['POST'])
@jwt_required()
def predict():
    data = request.json.get('symptoms')
    print("🧪 Received symptoms:", data)

    # Validate input
    if not isinstance(data, list) or len(data) != 16:
        return jsonify({'error': f'Expected 16 symptoms, got {len(data) if data else 0}'}), 400

    try:
        # Get user email from JWT token
        email = get_jwt_identity()
        users = load_users()
        user = next((u for u in users if u['email'] == email), None)

        if not user:
            return jsonify({'error': 'User not found'}), 404

        # Only symptoms are used — no gender in prediction
        input_array = np.array([data])  # shape: (1, 16)

        prediction_encoded = model.predict(input_array)[0]
        prediction_label = label_encoder.inverse_transform([prediction_encoded])[0]

        # Health suggestions based on prediction
        suggestions = {
            "Fever": "Stay hydrated and rest. Consult a doctor if fever persists.",
            "Cold": "Take warm liquids and rest. Consider steam inhalation.",
            "Flu": "Stay warm, hydrate well, and take meds if needed.",
            "COVID-19": "Isolate and get tested. Consult your doctor.",
            "Stomach Infection": "Avoid outside food. Drink ORS and stay clean.",
            "Gastritis": "Eat light meals and avoid spicy food.",
            "Asthma": "Use your inhaler and avoid dusty environments.",
            "Pneumonia": "Seek immediate medical help.",
            "Allergy": "Avoid allergens and consult a specialist.",
            "Migraine": "Rest in a dark, quiet room. Avoid triggers."
        }

        return jsonify({
            'prediction': prediction_label,
            'suggestion': suggestions.get(prediction_label, "Please consult a healthcare provider.")
        })

    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

# ---------------------------
# Start Server
# ---------------------------
if __name__ == '__main__':
    app.run(debug=True)
