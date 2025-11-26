import numpy as np 
from sklearn.linear_model import LogisticRegression 
import pickle 
# Example training data (Age, Gender, BP, Sugar), and 0/1 for disease presence 
X = np.array([ 
[25, 1, 120, 85], 
[40, 0, 140, 95], 
[35, 1, 130, 89], 
[50, 0, 150, 110] 
]) 
y = [0, 1, 0, 1]  # 0: No disease, 1: Disease 
# Train a simple Logistic Regression model 
model = LogisticRegression() 
model.fit(X, y) 
# Save the trained model 
with open("model.pkl", "wb") as f: 
    pickle.dump(model, f) 
print("Model trained and saved as model.pkl")