ICT202: Obesity Level Prediction with Explainable AI (XAI)
Project Overview
This project focuses on predicting obesity levels using a Random Forest Classifier and validating the model's decisions through Explainable AI (XAI) techniques. The goal is to bridge the gap between high-performance "black box" algorithms and clinical interpretability, ensuring that model predictions are both accurate and trustworthy for healthcare professionals.

Dataset
The project utilizes the Estimation of Obesity Levels Based On Eating Habits and Physical Condition dataset from the UCI Machine Learning Repository.

Samples: 2,111

Features: 17 (Physical attributes and behavioral lifestyle habits)

Classes: 7 distinct obesity levels

XAI Techniques Implemented
To ensure transparency, this project implements a dual-scope explainability strategy:

SHAP (Global Explainability): Used to identify the most significant features across the entire dataset (e.g., Weight and Age).

LIME (Local Explainability): Used to "audit" individual predictions, providing a detailed breakdown of why a specific instance was classified into a certain category.

Key Results
Model Accuracy: 93.14%

Outputs:

shap_summary_plot.png: Global feature importance.

lime_explanation.html: Interactive local explanation dashboard.
