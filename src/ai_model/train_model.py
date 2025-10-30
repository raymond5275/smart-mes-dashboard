import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

df = pd.read_csv("C:\Projects\smart-mes-dashboard\data\sample_machine_data.csv")
df["label"] = df["status"].apply(lambda s: 1 if s=="STOP" else 0)
X = df[["spindle_load","temperature"]]
y = df["label"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)
joblib.dump(model, "C:\Projects\smart-mes-dashboard\models\model.pkl")
print("Model trained and saved.")
