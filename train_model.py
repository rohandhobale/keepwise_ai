import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ==========================================
# 1. ADVANCED DATA GENERATION (The "Realism")
# ==========================================
print("🔄 Generating realistic HR dataset...")
np.random.seed(42)
n_samples = 3000

# Base features
satisfaction = np.random.normal(0.6, 0.2, n_samples) # Bell curve centered at 0.6
satisfaction = np.clip(satisfaction, 0.05, 1.0) # Keep within 0-1

last_evaluation = np.random.normal(0.7, 0.15, n_samples)
last_evaluation = np.clip(last_evaluation, 0.3, 1.0)

projects = np.random.randint(2, 8, n_samples)

# Logic: Hours are often related to projects. More projects = More hours.
average_montly_hours = (projects * 40) + np.random.normal(0, 20, n_samples)
average_montly_hours = np.clip(average_montly_hours, 130, 310)

time_spend_company = np.random.randint(2, 10, n_samples)
work_accident = np.random.choice([0, 1], n_samples, p=[0.85, 0.15])
promotion_last_5years = np.random.choice([0, 1], n_samples, p=[0.95, 0.05])

# Create DataFrame
df = pd.DataFrame({
    'satisfaction_level': satisfaction,
    'last_evaluation': last_evaluation,
    'number_project': projects,
    'average_montly_hours': average_montly_hours,
    'time_spend_company': time_spend_company,
    'work_accident': work_accident,
    'promotion_last_5years': promotion_last_5years
})

# ==========================================
# 2. DEFINING COMPLEX BEHAVIOR PATTERNS
# ==========================================
# We simulate 3 distinct types of employees who leave:

# Pattern A: "Burnout" (High Hours + Low Satisfaction)
burnout = (df['average_montly_hours'] > 260) & (df['satisfaction_level'] < 0.5)

# Pattern B: "Boredom" (Low Projects + High Evaluation + No Promotion)
boredom = (df['number_project'] < 3) & (df['last_evaluation'] > 0.7) & (df['promotion_last_5years'] == 0)

# Pattern C: "Bad Management" (Medium Satisfaction + Long Tenure + No Promotion)
stagnation = (df['time_spend_company'] > 5) & (df['satisfaction_level'] < 0.6) & (df['promotion_last_5years'] == 0)

# Combine patterns
df['left'] = np.where(burnout | boredom | stagnation, 1, 0)

# Add "Noise" (Real life isn't perfect, sometimes happy people leave too)
# We flip 5% of the labels randomly to make the model work harder
noise_indices = np.random.choice(df.index, size=int(n_samples * 0.05), replace=False)
df.loc[noise_indices, 'left'] = 1 - df.loc[noise_indices, 'left']

print(f"✅ Dataset created. Total: {len(df)}, Attrition Rate: {df['left'].mean():.2%}")

# ==========================================
# 3. HYPERPARAMETER TUNING (The "Optimization")
# ==========================================
print("\n⚙️  Starting Grid Search Optimization (This helps find the 'Best' brain)...")

X = df.drop('left', axis=1)
y = df['left']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define the "Grid" of settings to test
param_grid = {
    'n_estimators': [50, 100, 200],      # Number of decision trees
    'max_depth': [None, 10, 20, 30],     # How deep each tree can go
    'min_samples_split': [2, 5, 10],     # Minimum samples to split a node
    'class_weight': ['balanced', None]   # Handle imbalance automatically
}

# The AI trainer
grid_search = GridSearchCV(estimator=RandomForestClassifier(random_state=42),
                           param_grid=param_grid,
                           cv=3,             # Cross-validation (3-fold)
                           n_jobs=-1,        # Use all CPU cores
                           verbose=1)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
print(f"🏆 Best Parameters Found: {grid_search.best_params_}")

# ==========================================
# 4. EVALUATION & SAVING
# ==========================================
print("\n📊 Model Evaluation Report:")
y_pred = best_model.predict(X_test)
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save the OPTIMIZED model
joblib.dump(best_model, 'retention_model.pkl')
print("\n💾 Optimized 'well-trained' model saved as 'retention_model.pkl'")