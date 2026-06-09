import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def load_data(filepath):
    try:
        df = pd.read_csv(filepath)
        print(f"[OK] Data loaded successfully from {filepath}")
        
        feature_cols = ['r', 'i', 'z', 'redshift', 'hotter_temperature', 'cooler_temperature']
        
        X = df[feature_cols]
        y = df['class']
        
        return X, y
    
    except FileNotFoundError:
        print(f"[ERROR] File '{filepath}' not found!")
        print("Please run the EDA notebook first to generate the cleaned data.")
        return None, None

def train_and_evaluate_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    print("[WAIT] Training Random Forest model with 100 estimators...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("[OK] Model trained successfully!\n")
    
    print("-" * 40)
    print("🎯 FINAL MODEL EVALUATION")
    print("-" * 40)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Accuracy Score: {accuracy:.2%}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

def main():
    """Główna funkcja sterująca aplikacją."""
    print("========================================")
    print("🌟 CELESTIAL OBJECT CLASSIFICATION 🌟")
    print("========================================\n")
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    filepath = os.path.join(current_dir, '..', 'notebooks', 'cleaned_astro_data.csv')
    
    X, y = load_data(filepath)
    
    if X is not None and y is not None:
        train_and_evaluate_model(X, y)
if __name__ == "__main__":
    main()