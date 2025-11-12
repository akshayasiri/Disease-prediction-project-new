# Disease-prediction-project-new
checking symptoms and giving accurate prediction
# Disease Prediction - Toy Demo

This is a small educational project that demonstrates:
- training a simple ML model on a tiny synthetic dataset
- saving the model
- predicting via CLI or a lightweight Flask web app

Files:
- data.csv : synthetic dataset
- train_model.py : trains and saves model.pkl
- model.pkl : trained model (created after running train_model.py)
- predict.py : simple CLI predictor
- app.py : minimal Flask web app to predict from a form
- requirements.txt : python dependencies

Usage:
1. Create a virtualenv and install dependencies:
   python -m venv venv
   source venv/bin/activate   # on Windows: venv\Scripts\activate
   pip install -r requirements.txt

2. Train model:
   python train_model.py

3. Run CLI predictor:
   python predict.py

4. Run web app:
   python app.py

Note: This is a toy demo for learning and portfolio purposes only. Not for medical use.
