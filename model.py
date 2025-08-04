import pickle
import os

# Get the current directory (tech folder)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the trained model
model_path = os.path.join(BASE_DIR, 'model.pkl')
model = pickle.load(open(model_path, 'rb'))

# Load the scaler
scaler_path = os.path.join(BASE_DIR, 'scalar.pkl')
scaler = pickle.load(open(scaler_path, 'rb'))

def predict_heart_disease(data):
    # Scale the input data
    data_scaled = scaler.transform(data)
    # Predict using the model
    prediction = model.predict(data_scaled)
    return int(prediction[0])  # Return as integer
