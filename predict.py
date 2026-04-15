import pickle
import numpy as np
import pandas as pd
import sys

try:
    with open("model.pkl", "rb") as f:
        data = pickle.load(f)
except FileNotFoundError:
    print("Ошибка: Файл model.pkl не найден. Сначала запустите train.py.")
    sys.exit(1)
except Exception as e:
    print(f"Ошибка при загрузке модели: {e}")
    sys.exit(1)

if isinstance(data, dict):
    model = data.get("model")
    scaler = data.get("scaler")
    le = data.get("label_encoder")
else:
    model = data
    scaler = None
    le = None

if model is None:
    print("Ошибка: Модель не найдена в model.pkl")
    sys.exit(1)

print("--- Программа прогноза прибыли ---")

try:
    if le is not None:
        areas = list(le.classes_)
        print(f"Доступные города: {areas}")
        selected_area = input("Введите название города из списка: ").strip()

        if selected_area not in areas:
            print("Ошибка: Такого города нет в списке.")
            sys.exit(1)
        area_idx = le.transform([selected_area])[0]
    else:
        print("Предупреждение: label_encoder не найден. Прогноз может быть неточным или невозможным.")
        area_idx = 0 # Или можно запросить индекс напрямую

    m_spend = float(input("Введите затраты на Маркетинг: "))
    admin = float(input("Введите затраты на Администрирование: "))
    transport = float(input("Введите затраты на Транспорт: "))

    # Создаем DataFrame с именами признаков, как при обучении
    input_df = pd.DataFrame([[m_spend, admin, transport, area_idx]], 
                            columns=["Marketing Spend", "Administration", "Transport", "Area"])

    if scaler is not None:
        input_data = scaler.transform(input_df)
    else:
        input_data = input_df

    prediction = model.predict(input_data)[0]
    print(f"\nПРЕДСКАЗАННАЯ ПРИБЫЛЬ: {prediction:.2f}")

except ValueError:
    print("Ошибка: Введите корректные числовые значения.")
except Exception as e:
    print(f"Произошла ошибка при расчете: {e}")