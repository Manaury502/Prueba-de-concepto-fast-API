import requests

# Estructura limpia de registros individuales
data = [
    [4.3, 3.0, 1.1, 0.1],
    [5.8, 4.0, 1.2, 0.2],
    [5.7, 4.4, 1.5, 0.4],
    [5.4, 3.9, 1.3, 0.4],
    [5.1, 3.5, 1.4, 0.3],
    [5.7, 3.8, 1.7, 0.3],
    [5.1, 3.8, 1.5, 0.3],
    [5.4, 3.4, 1.7, 0.2],
    [5.1, 3.7, 1.5, 0.4],
    [4.6, 3.6, 1.0, 0.2],
    [5.1, 3.3, 1.7, 0.5],
    [4.8, 3.4, 1.9, 0.2]
]

url = 'http://127.0.0.1:8000/predict'

predictions = []
for record in data:
    # Usando 'json=' pasamos el diccionario directamente y requests maneja el encoding y los headers
    response = requests.post(url, json={'features': record})
    
    if response.status_code == 200:
        predictions.append(response.json()['predicted_class'])
    else:
        print(f"Error en record {record}: Código {response.status_code} -> {response.text}")

print("\n--- Predicciones Finales ---")
print(predictions)