from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Загружаем модель при запуске
try:
    with open("model.pkl", "rb") as f:
        model_data = pickle.load(f)
except Exception as e:
    print(f"Ошибка при загрузке модели: {e}")
    model_data = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    if model_data is None:
        return jsonify({'error': 'Модель не загружена'}), 500
        
    data = request.json 
    
    try:
        # Проверяем наличие всех компонентов
        model = model_data.get('model')
        scaler = model_data.get('scaler')
        le = model_data.get('label_encoder')
        
        if model is None or le is None:
             return jsonify({'error': 'Компоненты модели не найдены'}), 500

        area_idx = le.transform([data['area']])[0]
        
        # Создаем DataFrame с именами признаков
        input_df = pd.DataFrame([[
            float(data['marketing_spend']),
            float(data['administration']),
            float(data['transport']),
            area_idx
        ]], columns=["Marketing Spend", "Administration", "Transport", "Area"])
        
        if scaler is not None:
            input_data = scaler.transform(input_df)
        else:
            input_data = input_df
            
        prediction = model.predict(input_data)[0]
        
        return jsonify({'prediction': round(float(prediction), 2)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)


    