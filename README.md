# Credit_Card_Fraud_Detection_SVM
## Overview
This project focuses on detecting fraudulent credit card transactions using a Support Vector Machine (SVM) model. It addresses the challenge of highly imbalanced data and evaluates model performance using advanced metrics beyond accuracy.
## Objectives
Detect fraudulent transactions effectively
Handle imbalanced dataset scenarios
Evaluate model using robust metrics like ROC-AUC, PR-AUC, MCC
Deploy a simple Flask web application for real-time predictions
## Model used:
Support Vector Machine (SVM)
Kernel: Linear
Handles high-dimensional data efficiently
Suitable for binary classification problems
## Evaluation Metrics
Balanced Test Set Performance
Accuracy: 94.59%
Precision: 95.04%
Recall: 93.71%
F1-Score: 0.9437
ROC-AUC: 0.9850
PR-AUC: 0.9876
MCC: 0.8918
Real-World (Imbalanced) Performance
Accuracy: 95.48%
Precision: 2.45%
Recall: 89.72%
F1-Score: 0.0477
ROC-AUC: 0.9837
PR-AUC: 0.3877
MCC: 0.1441
## Key Insights
High recall ensures most fraud cases are detected
Low precision in real-world data indicates many false alarms
Shows the importance of:
Handling imbalanced datasets properly
Threshold tuning for practical deployment
## Tech Stack
Python
Scikit-learn
NumPy, Pandas
Matplotlib / Seaborn
Flask
## How to Run:
Clone the repository:
git clone <your-repo-link>
cd <repo-name>
Install dependencies:
pip install -r requirements.txt
Run the Flask app:
python app.py
Open in browser:
http://127.0.0.1:5000/
## Conclusion
This project demonstrates that while SVM performs well on balanced datasets, real-world fraud detection requires careful handling of class imbalance and decision thresholds to reduce false positives.
## Acknowledgement:
Dataset: Credit Card Fraud Detection Dataset (public dataset)
