from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("fake_job_classifier_text_cat.joblib")

# Input fields used in model
text_features = ['title', 'company_profile', 'description', 'requirements', 'benefits']
cat_features = ['employment_type', 'required_experience', 'required_education', 'industry', 'function']

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Collect data from form
        data = {field: request.form.get(field, '') for field in text_features + cat_features}
        input_df = pd.DataFrame([data])
        
        # Predict
        prediction = model.predict(input_df)[0]
        label = "FAKE" if prediction == 1 else "REAL"
        
        return render_template("result.html", result=label)

if __name__ == '__main__':
    app.run(debug=True)
