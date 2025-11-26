import pickle 
import sys 
# Load model 
with open("model.pkl", "rb") as f: 
    model = pickle.load(f) 
# Simulate input 
input_data = [[45, 1, 120, 85]]  # Example: age, gender, bp, sugar 
# Predict 
prediction = model.predict(input_data) 
print("Predicted Disease:", prediction[0])