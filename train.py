import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle

df = pd.read_csv("profit_predict.csv")
df.dropna(inplace=True) 
le = LabelEncoder()
df["Area"] = le.fit_transform(df["Area"])

X = df[["Marketing Spend", "Administration", "Transport", "Area"]]
y = df["Profit"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_scaled, y_train) 

with open('model.pkl', 'wb') as f:
    pickle.dump({
        "model": model,
        "scaler": scaler,
        "label_encoder": le
    }, f)

predictions = model.predict(X_test_scaled) 
accuracy = model.score(X_test_scaled, y_test) 
print(f"Точность модели: {accuracy * 100:.2f}%")

plt.figure(figsize=(8, 5))
plt.scatter(y_test, predictions, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.title("Насколько точен прогноз?")
plt.xlabel("Реальная прибыль")
plt.ylabel("Предсказанная прибыль")
plt.show()