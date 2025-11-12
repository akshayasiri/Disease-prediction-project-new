from flask import Flask, render_template_string, request
import pickle
import pandas as pd

app = Flask(__name__)
with open("model.pkl","rb") as f:
    data = pickle.load(f)
model = data["model"]
le = data["le"]

TEMPLATE = '''
<!doctype html>
<html>
  <head>
    <title>Disease Predictor</title>
    <style>
      body { font-family: Arial, sans-serif; padding: 20px; background: #f6f8fa; }
      .card { background: white; padding: 20px; border-radius: 8px; max-width: 500px; margin: auto; box-shadow: 0 4px 12px rgba(0,0,0,0.1); }
      label { display:block; margin:8px 0; }
      button { margin-top:12px; padding:8px 12px; }
    </style>
  </head>
  <body>
    <div class="card">
      <h2>Disease Predictor (Toy Demo)</h2>
      <form method="post">
        {% for f in features %}
          <label>{{f.replace('_',' ').title()}}:
            <select name="{{f}}">
              <option value="1">Yes</option>
              <option value="0" selected>No</option>
            </select>
          </label>
        {% endfor %}
        <button type="submit">Predict</button>
      </form>
      {% if prediction %}
        <h3>Prediction: {{prediction}}</h3>
      {% endif %}
      <p style="font-size:12px;color:#666">This is a toy demo model for learning purposes only.</p>
    </div>
  </body>
</html>
'''

@app.route("/", methods=["GET","POST"])
def home():
    features = ['fever','cough','sore_throat','fatigue','body_ache','headache','nausea']
    prediction = None
    if request.method == "POST":
        vals = [int(request.form.get(f,0)) for f in features]
        X = pd.DataFrame([vals], columns=features)
        pred = model.predict(X)
        prediction = le.inverse_transform(pred)[0]
    return render_template_string(TEMPLATE, features=features, prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
