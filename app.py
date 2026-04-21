from flask import Flask, request, render_template, send_file
import pandas as pd
import joblib, json, io

app = Flask(__name__)


pipeline = joblib.load('fraud_pipeline.joblib')
with open('features.json', 'r') as f:
    FEATURES = json.load(f)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file part", 400

    file = request.files['file']

    if file.filename == '':
        return "No selected file", 400

    try:
        df = pd.read_csv(file)
    except Exception as e:
        return f"Error reading CSV: {e}", 400

   
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return render_template('results.html', error=f"Missing columns: {missing}")

    
    X = df[FEATURES].values
    preds = pipeline.predict(X)

    out = df.copy()
    out['prediction'] = preds
    out['label'] = out['prediction'].map({1: 'Fraud', 0: 'Non-Fraud'})

   
    total = len(out)
    frauds = int((out['prediction'] == 1).sum())
    nonfrauds = total - frauds

  
    csv_io = io.StringIO()
    out.to_csv(csv_io, index=False)
    csv_text = csv_io.getvalue()

    
    preview_html = out.head(200).to_html(index=False, classes='table table-sm table-hover')

    return render_template(
        'results.html',
        table=preview_html,
        csv_text=csv_text,
        total=total,
        frauds=frauds,
        nonfrauds=nonfrauds
    )


@app.route('/download', methods=['POST'])
def download():
    csv_text = request.form.get('csv_text')

    if not csv_text:
        return "No data to download", 400

    return send_file(
        io.BytesIO(csv_text.encode()),
        mimetype='text/csv',
        as_attachment=True,
        download_name='predictions.csv'
    )


if __name__ == '__main__':
    app.run(debug=True)

