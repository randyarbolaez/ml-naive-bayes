from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import os
 
# Define the input data schema using Pydantic
class InputData(BaseModel):
    Stage_fear: int
    Drained_after_socializing: int
 
# Initialize FastAPI app
app = FastAPI(title="Introvert vs Extrovert API Binary Categories")

 
# Load the model during startup
model_path = os.path.join("model", "naive_bayes.pkl")
with open(model_path, 'rb') as f:
    model = pickle.load(f)
 
@app.post("/predict")
def predict(data: InputData):
    # Prepare the data for prediction
    input_features = [[data.Stage_fear, data.Drained_after_socializing]]
    
    # Make prediction using the loaded model
    prediction = model.predict(input_features)
    
    # Return the prediction result
    return {"Introvert OR Extrovert": prediction[0]}