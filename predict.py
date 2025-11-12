import pickle
import pandas as pd

with open("model.pkl","rb") as f:
    data = pickle.load(f)
model = data["model"]
le = data["le"]

print("Enter symptoms as 1 (yes) or 0 (no).")
features = ['fever','cough','sore_throat','fatigue','body_ache','headache','nausea']
vals = []
for feat in features:
    v = input(f"{feat}: ").strip()
    if v not in ('0','1'):
        v = '0'
    vals.append(int(v))
X = pd.DataFrame([vals], columns=features)
pred = model.predict(X)
print("Predicted disease:", le.inverse_transform(pred)[0])
