# ============================================================
#   AI-Based Credit Risk Prediction System
#   Libraries: pandas, numpy, scikit-learn, matplotlib, seaborn
# ============================================================

# ── STEP 1: Libraries Import ─────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("   AI-Based Credit Risk Prediction System")
print("=" * 50)
print("\n✅ STEP 1: Libraries load ho gayi")

# ── STEP 2: Data Load ────────────────────────────────────────
df      = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')

print("\n✅ STEP 2: Data load ho gaya")
print(f"   Training rows  : {df.shape[0]}")
print(f"   Training cols  : {df.shape[1]}")
print(f"   Test rows      : {test_df.shape[0]}")

print("\n--- Pehli 3 rows ---")
print(df.head(3).to_string())

# ── STEP 3: Data Explore ─────────────────────────────────────
print("\n✅ STEP 3: Data Exploration")
print("\n--- Missing Values (khali jagah) ---")
print(df.isnull().sum())

print("\n--- Loan Status count ---")
print(df['Loan_Status'].value_counts())
# Y = Approved, N = Rejected

# ── STEP 4: Data Clean ───────────────────────────────────────
def clean_data(data):
    # Missing values fill karo
    for col in ['Gender', 'Married', 'Dependents', 'Self_Employed',
                'Loan_Amount_Term', 'Credit_History']:
        if col in data.columns:
            data[col] = data[col].fillna(data[col].mode()[0])

    if 'LoanAmount' in data.columns:
        data['LoanAmount'] = data['LoanAmount'].fillna(data['LoanAmount'].median())

    if 'CoapplicantIncome' in data.columns:
        data['CoapplicantIncome'] = data['CoapplicantIncome'].fillna(0)

    # Text ko number mein badlo (Encoding)
    le = LabelEncoder()
    cat_cols = ['Gender', 'Married', 'Dependents',
                'Education', 'Self_Employed', 'Property_Area']
    for col in cat_cols:
        if col in data.columns:
            data[col] = le.fit_transform(data[col].astype(str))

    # Koi bhi bacha hua NaN fill karo
    data = data.fillna(data.median(numeric_only=True))

    return data

df      = clean_data(df)
test_df = clean_data(test_df)

# Target column encode karo
le2 = LabelEncoder()
df['Loan_Status'] = le2.fit_transform(df['Loan_Status'])
# Y (Approved) = 1, N (Rejected) = 0

print("\n✅ STEP 4: Data clean aur encode ho gaya")

# ── STEP 5: Features Select ──────────────────────────────────
features = ['Gender', 'Married', 'Dependents', 'Education',
            'Self_Employed', 'ApplicantIncome', 'CoapplicantIncome',
            'LoanAmount', 'Loan_Amount_Term', 'Credit_History',
            'Property_Area']

X = df[features]
y = df['Loan_Status']

print("\n✅ STEP 5: Features select ho gayi")
print(f"   Input features : {len(features)}")
print(f"   Total samples  : {len(X)}")

# ── STEP 6: Train Test Split ─────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n✅ STEP 6: Data split ho gaya")
print(f"   Training   : {X_train.shape[0]} rows (80%)")
print(f"   Testing    : {X_test.shape[0]}  rows (20%)")

# ── STEP 7: Models Train ─────────────────────────────────────
print("\n✅ STEP 7: Models train ho rahe hain...")

# Model 1 - Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_acc  = accuracy_score(y_test, lr_pred)
print(f"   Logistic Regression train hua ✅")

# Model 2 - Decision Tree
dt = DecisionTreeClassifier(random_state=42, max_depth=5)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_acc  = accuracy_score(y_test, dt_pred)
print(f"   Decision Tree train hua       ✅")

# Model 3 - Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc  = accuracy_score(y_test, rf_pred)
print(f"   Random Forest train hua       ✅")

# ── STEP 8: Results ──────────────────────────────────────────
print("\n" + "=" * 50)
print("   MODEL ACCURACY RESULTS")
print("=" * 50)
print(f"   Logistic Regression : {lr_acc*100:.2f}%")
print(f"   Decision Tree       : {dt_acc*100:.2f}%")
print(f"   Random Forest       : {rf_acc*100:.2f}%")

best_acc = max(lr_acc, dt_acc, rf_acc)
if best_acc == rf_acc:
    best = "Random Forest"
elif best_acc == lr_acc:
    best = "Logistic Regression"
else:
    best = "Decision Tree"
print(f"\n   🏆 Best Model: {best} ({best_acc*100:.2f}%)")

print("\n--- Detailed Report (Random Forest) ---")
print(classification_report(y_test, rf_pred,
      target_names=['High Risk (N)', 'Low Risk (Y)']))

# ── STEP 9: Graphs ───────────────────────────────────────────

# Graph 1 - Accuracy Comparison
models_list = ['Logistic\nRegression', 'Decision\nTree', 'Random\nForest']
accuracies  = [lr_acc*100, dt_acc*100, rf_acc*100]
colors      = ['#4C72B0', '#55A868', '#C44E52']

plt.figure(figsize=(8, 5))
bars = plt.bar(models_list, accuracies, color=colors, width=0.5)
plt.title('Model Accuracy Comparison', fontsize=16, fontweight='bold')
plt.ylabel('Accuracy (%)', fontsize=12)
plt.ylim([0, 105])
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 1,
             f'{acc:.1f}%', ha='center', fontweight='bold', fontsize=12)
plt.tight_layout()
plt.savefig('accuracy_comparison.png', dpi=150)
plt.close()
print("\n✅ Graph 1 save: accuracy_comparison.png")

# Graph 2 - Confusion Matrix
cm = confusion_matrix(y_test, rf_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['High Risk', 'Low Risk'],
            yticklabels=['High Risk', 'Low Risk'],
            annot_kws={"size": 14})
plt.title('Confusion Matrix - Random Forest', fontsize=14, fontweight='bold')
plt.ylabel('Actual', fontsize=12)
plt.xlabel('Predicted', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.close()
print("✅ Graph 2 save: confusion_matrix.png")

# Graph 3 - Feature Importance
importances = rf.feature_importances_
feat_df = pd.DataFrame({'Feature': features, 'Importance': importances})
feat_df = feat_df.sort_values('Importance', ascending=True)

plt.figure(figsize=(8, 6))
plt.barh(feat_df['Feature'], feat_df['Importance'], color='#4C72B0')
plt.title('Feature Importance - Random Forest', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score', fontsize=12)
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.close()
print("✅ Graph 3 save: feature_importance.png")

# Graph 4 - Loan Status Distribution
plt.figure(figsize=(6, 4))
labels_pie = ['Approved (Low Risk)', 'Rejected (High Risk)']
sizes      = df['Loan_Status'].value_counts().values
colors_pie = ['#55A868', '#C44E52']
plt.pie(sizes, labels=labels_pie, colors=colors_pie,
        autopct='%1.1f%%', startangle=90,
        textprops={'fontsize': 11})
plt.title('Loan Approval Distribution', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('loan_distribution.png', dpi=150)
plt.close()
print("✅ Graph 4 save: loan_distribution.png")

# ── STEP 10: Naya Applicant Test ─────────────────────────────
print("\n" + "=" * 50)
print("   NAYA APPLICANT TEST")
print("=" * 50)

def predict_applicant(income, loan_amount, credit_history,
                       coapplicant_income=0, loan_term=360,
                       gender=1, married=1, dependents=0,
                       education=0, self_employed=0, property_area=2):
    applicant = np.array([[gender, married, dependents, education,
                           self_employed, income, coapplicant_income,
                           loan_amount, loan_term, credit_history,
                           property_area]])
    pred  = rf.predict(applicant)[0]
    proba = rf.predict_proba(applicant)[0]
    conf  = max(proba) * 100

    if pred == 1:
        result = "✅ LOW RISK  — Loan APPROVE ho sakta hai"
    else:
        result = "❌ HIGH RISK — Loan REJECT ho sakta hai"

    return result, conf

# --- Test Case 1 ---
r1, c1 = predict_applicant(income=6000, loan_amount=150,
                            credit_history=1, coapplicant_income=2000)
print(f"\nApplicant 1 (Income: 6000, Credit: Achha)")
print(f"Result     : {r1}")
print(f"Confidence : {c1:.1f}%")

# --- Test Case 2 ---
r2, c2 = predict_applicant(income=2000, loan_amount=400,
                            credit_history=0, coapplicant_income=0)
print(f"\nApplicant 2 (Income: 2000, Credit: Bura)")
print(f"Result     : {r2}")
print(f"Confidence : {c2:.1f}%")

# --- Test Case 3 ---
r3, c3 = predict_applicant(income=4500, loan_amount=200,
                            credit_history=1, coapplicant_income=1000)
print(f"\nApplicant 3 (Income: 4500, Credit: Achha)")
print(f"Result     : {r3}")
print(f"Confidence : {c3:.1f}%")

print("\n" + "=" * 50)
print("   PROJECT COMPLETE! 🎉")
print("=" * 50)
print("\nSave hui files:")
print("  📊 accuracy_comparison.png")
print("  📊 confusion_matrix.png")
print("  📊 feature_importance.png")
print("  📊 loan_distribution.png")