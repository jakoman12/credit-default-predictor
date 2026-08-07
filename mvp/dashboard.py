"""
MVP Deployment

A Gradio dashboard serving the trained random forest. A user enters a
client's profile; the app engineers the same features used in
training (UTIL_RATIO, ZERO_OR_NEG_BILL, collapsed PAY status),
scales them with the training scaler, and returns a default
probability plus a flag decision at an adjustable threshold.
"""

import json
import joblib
import numpy as np
import pandas as pd
import gradio as gr

model = joblib.load('models/model_rf.joblib')
scaler = joblib.load('models/scaler.joblib')
with open('models/model_metadata.json') as f:
    META = json.load(f)
FEATURES = META['feature_names']

EDUCATION_MAP = {"Graduate school": 1, "University": 2,
                 "High school": 3, "Other": 4}
MARRIAGE_MAP = {"Married": 1, "Single": 2, "Other": 3}
SEX_MAP = {"Male": 1, "Female": 2}


def predict(limit_bal, age, sex, education, marriage,
            bill_amt, pay_amt, months_delinq_now, months_delinq_past,
            threshold):
    # Engineer the same features used in training
    util_ratio = bill_amt / limit_bal if limit_bal > 0 else 0.0
    zero_or_neg = 1 if bill_amt <= 0 else 0

    row = {
        'LIMIT_BAL': limit_bal,
        'SEX': SEX_MAP[sex],
        'EDUCATION': EDUCATION_MAP[education],
        'MARRIAGE': MARRIAGE_MAP[marriage],
        'AGE': age,
    }
    for i in range(1, 7):
        row[f'BILL_AMT{i}'] = bill_amt
        row[f'PAY_AMT{i}'] = pay_amt
    row['PAY_0_STATUS'] = months_delinq_now
    for c in ['PAY_2_STATUS', 'PAY_3_STATUS', 'PAY_4_STATUS',
              'PAY_5_STATUS', 'PAY_6_STATUS']:
        row[c] = months_delinq_past
    row['UTIL_RATIO'] = util_ratio
    row['ZERO_OR_NEG_BILL'] = zero_or_neg

    X = pd.DataFrame([row])[FEATURES]
    X_scaled = scaler.transform(X)
    proba = float(model.predict_proba(X_scaled)[0, 1])
    flagged = proba >= threshold

    decision = "FLAG FOR REVIEW" if flagged else "NO FLAG"
    summary = (
        f"Default probability: {proba:.1%}\n"
        f"Decision at threshold {threshold:.2f}: {decision}\n\n"
        f"Engineered features for this client:\n"
        f"  UTIL_RATIO = {util_ratio:.2f} "
        f"(bill is {util_ratio:.0%} of credit limit)\n"
        f"  ZERO_OR_NEG_BILL = {zero_or_neg}"
    )
    # Bar output for at-a-glance reading
    label_probs = {"Default": proba, "No default": 1 - proba}
    return label_probs, summary


with gr.Blocks(title="Credit Default Risk Dashboard") as demo:
    gr.Markdown(
        "# Credit Default Risk Dashboard\n"
        "Predicts the probability that a credit card client defaults on "
        "next month's payment, using a random forest trained on the UCI "
        f"Default of Credit Card Clients dataset "
        f"(test ROC-AUC {META['test_roc_auc']}). Amounts are in NT dollars.\n\n"
        "*MVP simplification: one recent bill and payment amount are "
        "applied across all six monthly columns.*"
    )
    with gr.Row():
        with gr.Column():
            limit_bal = gr.Number(label="Credit limit (LIMIT_BAL)",
                                  value=140000, minimum=10000)
            age = gr.Slider(21, 79, value=34, step=1, label="Age")
            sex = gr.Radio(list(SEX_MAP), value="Female", label="Sex")
            education = gr.Dropdown(list(EDUCATION_MAP),
                                    value="University", label="Education")
            marriage = gr.Dropdown(list(MARRIAGE_MAP),
                                   value="Single", label="Marital status")
        with gr.Column():
            bill_amt = gr.Number(label="Most recent bill amount",
                                 value=22000)
            pay_amt = gr.Number(label="Most recent payment amount",
                                value=2100, minimum=0)
            months_delinq_now = gr.Slider(
                0, 8, value=0, step=1,
                label="Months delinquent NOW (0 = not late)")
            months_delinq_past = gr.Slider(
                0, 8, value=0, step=1,
                label="Typical months delinquent, prior 5 months")
            threshold = gr.Slider(
                0.30, 0.60, value=META['recommended_threshold'], step=0.05,
                label="Decision threshold (business tradeoff: lower = "
                      "catch more defaulters, more false alarms)")
    btn = gr.Button("Assess risk", variant="primary")
    with gr.Row():
        out_label = gr.Label(label="Risk assessment")
        out_text = gr.Textbox(label="Details", lines=7)
    btn.click(
        predict,
        inputs=[limit_bal, age, sex, education, marriage, bill_amt,
                pay_amt, months_delinq_now, months_delinq_past, threshold],
        outputs=[out_label, out_text],
    )

if __name__ == '__main__':
    demo.launch()
