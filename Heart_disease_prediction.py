# heart_disease_prediction_improved.py
import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Enhanced Data Loading and Exploration
def load_data(filepath):
    """Load and explore dataset with basic stats"""
    try:
        data = pd.read_csv(filepath)
        print("\n=== Data Overview ===")
        print(f"Shape: {data.shape}")
        print(f"\nMissing Values:\n{data.isnull().sum()}")
        print(f"\nTarget Distribution:\n{data['target'].value_counts(normalize=True)}")
        return data
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

# 2. Improved Preprocessing
def preprocess_data(data):
    """Handle data preprocessing"""
    X = data.drop(columns='target')
    y = data['target']
    
    # Feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return train_test_split(X_scaled, y, test_size=0.2, stratify=y, random_state=42)

# 3. Model Training with Cross-Validation
def train_model(X_train, y_train):
    """Train and compare multiple models"""
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Random Forest': RandomForestClassifier()
    }
    
    best_model = None
    best_score = 0
    
    for name, model in models.items():
        # Cross-validation
        scores = cross_val_score(model, X_train, y_train, cv=5)
        mean_score = np.mean(scores)
        print(f"\n{name} CV Accuracy: {mean_score:.2f} (+/- {np.std(scores):.2f})")
        
        if mean_score > best_score:
            best_score = mean_score
            best_model = model
    
    # Train best model
    best_model.fit(X_train, y_train)
    return best_model

# 4. Enhanced Evaluation
def evaluate_model(model, X_test, y_test):
    """Generate comprehensive evaluation metrics"""
    y_pred = model.predict(X_test)
    
    print("\n=== Model Evaluation ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion matrix visualization
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title("Confusion Matrix")
    plt.show()

# 5. Prediction Interface
def predict_risk(model, input_data):
    """Make predictions with input validation"""
    try:
        input_array = np.asarray(input_data).reshape(1, -1)
        prediction = model.predict(input_array)
        probability = model.predict_proba(input_array)[0]
        
        print("\n=== Prediction Result ===")
        if prediction[0] == 1:
            print(f"High Risk (Probability: {probability[1]:.2%})")
        else:
            print(f"Low Risk (Probability: {probability[0]:.2%})")
    except Exception as e:
        print(f"Prediction error: {e}")

# Main Execution
if __name__ == "__main__":
    # Load data
    heart_data = load_data('cleaned_merged_heart_dataset.csv')
    
    if heart_data is not None:
        # Preprocess
        X_train, X_test, y_train, y_test = preprocess_data(heart_data)
        
        # Train
        print("\n=== Training Models ===")
        model = train_model(X_train, y_train)
        
        # Evaluate
        evaluate_model(model, X_test, y_test)
        
        # Example prediction
        sample_input = [54, 1, 0, 122, 286, 0, 0, 116, 1, 3.2, 1, 2, 2]  # Example patient data
        predict_risk(model, sample_input)
        
        # Save model
        with open('heart_disease_model.pkl', 'wb') as f:
            pickle.dump(model, f)
        print("\nModel saved as 'heart_disease_model.pkl'")