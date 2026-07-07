from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import joblib
import numpy as np

# Cargar el modelo
model = joblib.load('app/model.joblib')

class_names = np.array(['setosa', 'versicolor', 'virginica'])

app = FastAPI()

# Definimos un esquema de validación para los datos de entrada
class PredictionInput(BaseModel):
    features: List[float]

@app.get('/')
def read_root():
    return {'message': 'Iris model API'}

@app.post('/predict')
def predict(payload: PredictionInput):
    """
    Predicts the class of a given set of features.

    Args:
        payload (PredictionInput): A dictionary containing the features to predict.
        e.g. {"features": [1.0, 2.0, 3.0, 4.0]}

    Returns:
        dict: A dictionary containing the predicted class.
    """         
    # Convertimos la lista validada a un array de NumPy y cambiamos la forma a (1, n)
    features = np.array(payload.features).reshape(1, -1)
    
    # Obtenemos la predicción del modelo (ej. [0])
    prediction = model.predict(features)
    
    # Extraemos el primer elemento numérico del índice para mapear el nombre de la clase
    idx = int(prediction[0])
    class_name = class_names[idx]
    
    return {'predicted_class': str(class_name)}