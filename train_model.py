import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

df = pd.read_csv("data.csv")
X = df.drop("disease", axis=1)
y = df["disease"]
le = LabelEncoder()
y_enc = le.fit_transform(y)

model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X, y_enc)

with open("model.pkl", "wb") as f:
    pickle.dump({"model": model, "le": le}, f)

print("Saved model.pkl")
