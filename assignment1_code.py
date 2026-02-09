# ICT202 Machine Learning - Assignment 1
# Student Name: Parth Kotak
# Student Number: 35562858

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import shap
import lime
import lime.lime_tabular
from ucimlrepo import fetch_ucirepo

# 1. Data Loading (Using ucimlrepo)
print("Step 1: Fetching data from UCI Repository...")

# fetch dataset
obesity_data = fetch_ucirepo(id=544)

# data (as pandas dataframes)
X = obesity_data.data.features
y = obesity_data.data.targets

# Check metadata to confirm it loaded
print(obesity_data.metadata)

# Missing Value Verification
print("\nStep 1.1: Checking for Missing Values...")

# Check for missing values in Features (X)
missing_X = X.isnull().sum()
print("\nMissing values in Features (X):")
print(missing_X[missing_X > 0]) # Only print columns that actually have missing values

# Check for missing values in Targets (y)
missing_y = y.isnull().sum()
print("\nMissing values in Targets (y):")
print(missing_y[missing_y > 0])

# Verification Logic
if X.isnull().sum().sum() == 0 and y.isnull().sum().sum() == 0:
    print("\n[VERIFIED] No missing values found in the dataset. Proceeding...")
else:
    print("\n[WARNING] Missing values detected! You may need imputation.")

# 2. Preprocessing (Data Preparation)
print("\nStep 2: Preprocessing...")

# The 'y' comes as a DataFrame, but we need a 1D array for the Encoder
# We select the first column of the y DataFrame
y = y.iloc[:, 0]

# Encode the Target labels, basically to convert "Obesity_Type_I" to numbers
le = LabelEncoder()
y_encoded = le.fit_transform(y)
target_names = le.classes_

# Encode Categorical Features in X (One-Hot Encoding)
# This converts text columns (like Gender) into numbers
categorical_cols = X.select_dtypes(include=['object']).columns
X_encoded = pd.get_dummies(X, columns=categorical_cols)

# Split the data into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y_encoded, test_size=0.2, random_state=42)

# 3. Training and Model Selection
print("Step 3: Training Random Forest Model...")

# Train the Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# 4. Evaluation (Validation)
print("Step 4: Evaluation...")

# Make predictions
y_pred = rf_model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.4f}")
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))

# 5. Prediction & Explainability (XAI)
print("Step 5: Generating Explainability Results...")

# Technique 1: SHAP (Global Explainability)
print("Generating SHAP plot...")

# Uniform font sizes for the shap summary plot
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 16,
    'axes.labelsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12
})

# Creating the SHAP Explainer
explainer_shap = shap.TreeExplainer(rf_model)
shap_values = explainer_shap.shap_values(X_test)

# 2. Setting Figure Size (Width=14, Height=10 gives plenty of room)
plt.figure(figsize=(14, 10))

# Generating the plot
# We use show=False so we can keep editing the layout before saving
if isinstance(shap_values, list):
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
else:
    shap.summary_plot(shap_values, X_test, show=False)

# 3. Adding Title with padding
plt.title("SHAP Global Feature Importance", pad=30)

# 4. Saving with 'bbox_inches' to prevent cutting off text
plt.tight_layout()
plt.savefig('shap_summary_plot.png', bbox_inches='tight', dpi=300)
print("SHAP plot saved as 'shap_summary_plot.png'")

# Technique 2: LIME (Local Explainability)

clean_target_names = [
    "Insuff. Weight", "Normal Weight", "Obese Type I",
    "Obese Type II", "Obese Type III", "Overwt. Level I", "Overwt. Level II"
]

explainer_lime = lime.lime_tabular.LimeTabularExplainer(
    training_data=np.array(X_train),
    feature_names=X_train.columns,
    class_names=clean_target_names,
    mode='classification'
)

# Explaining the prediction for the first person
idx = 0
exp = explainer_lime.explain_instance(
    X_test.iloc[idx].values,
    rf_model.predict_proba,
    num_features=10
)

# Saving the LIME explanation to HTML
exp.save_to_file('lime_explanation.html')
print("LIME explanation updated and saved as 'lime_explanation.html'")