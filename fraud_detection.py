"""
Credit Card Fraud Detection Using Logistic Regression
=====================================================

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, precision_recall_curve, f1_score
)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

class CreditCardFraudDetector:
    """
    A comprehensive credit card fraud detection system using Logistic Regression.
    """
    
    def __init__(self, dataset_path=None):
        """
        Initialize the fraud detector.
        
        Args:
            dataset_path (str): Path to the credit card dataset CSV file
        """
        self.dataset_path = dataset_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            random_state=42,
            max_iter=1000,
            class_weight='balanced'  # Handle imbalanced data
        )
        
    def load_data(self):
        """
        Load the credit card fraud dataset.
        """
        try:
            if self.dataset_path:
                self.df = pd.read_csv(self.dataset_path)
            else:
                # For demonstration, create a sample dataset structure
                print("No dataset path provided. Creating sample data structure...")
                self._create_sample_data()
            
            print(f"Dataset loaded successfully!")
            print(f"Shape: {self.df.shape}")
            return True
            
        except FileNotFoundError:
            print(f"Error: Dataset file not found at {self.dataset_path}")
            print("Creating sample data for demonstration...")
            self._create_sample_data()
            return False
        except Exception as e:
            print(f"Error loading dataset: {str(e)}")
            return False
    
    def _create_sample_data(self):
        """
        Create sample data for demonstration purposes.
        This mimics the structure of the Kaggle Credit Card Fraud Dataset.
        """
        np.random.seed(42)
        n_samples = 10000
        
        # Create features similar to the real dataset (V1-V28 are PCA transformed features)
        features = {}
        for i in range(1, 29):
            features[f'V{i}'] = np.random.normal(0, 1, n_samples)
        
        # Add Time and Amount features
        features['Time'] = np.random.uniform(0, 172800, n_samples)  # 48 hours in seconds
        features['Amount'] = np.random.exponential(scale=50, size=n_samples)
        
        # Create imbalanced target (fraud is rare - about 0.17% of transactions)
        fraud_ratio = 0.0017
        n_fraud = int(n_samples * fraud_ratio)
        class_labels = [1] * n_fraud + [0] * (n_samples - n_fraud)
        np.random.shuffle(class_labels)
        features['Class'] = class_labels
        
        # Make fraudulent transactions have different patterns
        fraud_indices = np.array(class_labels) == 1
        for i in range(1, 29):
            features[f'V{i}'][fraud_indices] += np.random.normal(2, 0.5, n_fraud)
        
        self.df = pd.DataFrame(features)
        print("Sample dataset created for demonstration.")
    
    def explore_data(self):
        """
        Perform exploratory data analysis on the dataset.
        """
        print("\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Basic info
        print(f"Dataset shape: {self.df.shape}")
        print(f"Missing values: {self.df.isnull().sum().sum()}")
        
        # Class distribution
        class_dist = self.df['Class'].value_counts()
        print(f"\nClass Distribution:")
        print(f"Normal transactions: {class_dist[0]} ({class_dist[0]/len(self.df)*100:.2f}%)")
        print(f"Fraudulent transactions: {class_dist[1]} ({class_dist[1]/len(self.df)*100:.2f}%)")
        
        # Statistical summary
        print("\nStatistical Summary:")
        print(self.df.describe())
        
        # Plot class distribution
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        self.df['Class'].value_counts().plot(kind='bar')
        plt.title('Class Distribution')
        plt.xlabel('Class (0: Normal, 1: Fraud)')
        plt.ylabel('Count')
        
        plt.subplot(1, 3, 2)
        plt.hist(self.df[self.df['Class'] == 0]['Amount'], bins=50, alpha=0.7, label='Normal', density=True)
        plt.hist(self.df[self.df['Class'] == 1]['Amount'], bins=50, alpha=0.7, label='Fraud', density=True)
        plt.xlabel('Amount')
        plt.ylabel('Density')
        plt.title('Amount Distribution by Class')
        plt.legend()
        plt.yscale('log')
        
        plt.subplot(1, 3, 3)
        correlation_matrix = self.df.corr()['Class'].drop('Class').sort_values(key=abs, ascending=False)[:10]
        correlation_matrix.plot(kind='bar')
        plt.title('Top 10 Features Correlated with Fraud')
        plt.xlabel('Features')
        plt.ylabel('Correlation with Class')
        
        plt.tight_layout()
        plt.show()
    
    def preprocess_data(self, balance_method='smote'):
        """
        Preprocess the data for machine learning.
        
        Args:
            balance_method (str): Method to handle imbalanced data ('smote', 'undersample', 'none')
        """
        print("\n" + "="*50)
        print("DATA PREPROCESSING")
        print("="*50)
        
        # Separate features and target
        X = self.df.drop('Class', axis=1)
        y = self.df['Class']
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set size: {self.X_train.shape}")
        print(f"Test set size: {self.X_test.shape}")
        
        # Scale the features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        # Handle imbalanced data
        if balance_method == 'smote':
            print("Applying SMOTE for balancing...")
            smote = SMOTE(random_state=42)
            self.X_train_balanced, self.y_train_balanced = smote.fit_resample(
                self.X_train_scaled, self.y_train
            )
        elif balance_method == 'undersample':
            print("Applying random undersampling...")
            undersampler = RandomUnderSampler(random_state=42)
            self.X_train_balanced, self.y_train_balanced = undersampler.fit_resample(
                self.X_train_scaled, self.y_train
            )
        else:
            print("No balancing applied...")
            self.X_train_balanced = self.X_train_scaled
            self.y_train_balanced = self.y_train
        
        print(f"Original training class distribution: {Counter(self.y_train)}")
        print(f"Balanced training class distribution: {Counter(self.y_train_balanced)}")
    
    def train_model(self):
        """
        Train the logistic regression model.
        """
        print("\n" + "="*50)
        print("MODEL TRAINING")
        print("="*50)
        
        # Train the model
        print("Training Logistic Regression model...")
        self.model.fit(self.X_train_balanced, self.y_train_balanced)
        
        # Cross-validation
        print("Performing cross-validation...")
        cv_scores = cross_val_score(
            self.model, self.X_train_balanced, self.y_train_balanced,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring='roc_auc'
        )
        
        print(f"Cross-validation AUC scores: {cv_scores}")
        print(f"Mean CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
    def evaluate_model(self):
        """
        Evaluate the trained model on the test set.
        """
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        # Make predictions
        y_pred = self.model.predict(self.X_test_scaled)
        y_pred_proba = self.model.predict_proba(self.X_test_scaled)[:, 1]
        
        # Calculate metrics
        auc_score = roc_auc_score(self.y_test, y_pred_proba)
        f1 = f1_score(self.y_test, y_pred)
        
        print(f"AUC Score: {auc_score:.4f}")
        print(f"F1 Score: {f1:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_pred)
        print(f"\nConfusion Matrix:")
        print(cm)
        
        # Plot evaluation metrics
        self._plot_evaluation_metrics(y_pred_proba)
        
        return {
            'auc_score': auc_score,
            'f1_score': f1,
            'confusion_matrix': cm,
            'classification_report': classification_report(self.y_test, y_pred, output_dict=True)
        }
    
    def _plot_evaluation_metrics(self, y_pred_proba):
        """
        Plot ROC curve, Precision-Recall curve, and confusion matrix.
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
        auc_score = roc_auc_score(self.y_test, y_pred_proba)
        
        axes[0, 0].plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.4f})')
        axes[0, 0].plot([0, 1], [0, 1], 'k--', label='Random')
        axes[0, 0].set_xlabel('False Positive Rate')
        axes[0, 0].set_ylabel('True Positive Rate')
        axes[0, 0].set_title('ROC Curve')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(self.y_test, y_pred_proba)
        
        axes[0, 1].plot(recall, precision, label='Precision-Recall Curve')
        axes[0, 1].set_xlabel('Recall')
        axes[0, 1].set_ylabel('Precision')
        axes[0, 1].set_title('Precision-Recall Curve')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, self.model.predict(self.X_test_scaled))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0])
        axes[1, 0].set_title('Confusion Matrix')
        axes[1, 0].set_xlabel('Predicted')
        axes[1, 0].set_ylabel('Actual')
        
        # Feature Importance (Coefficients)
        feature_importance = pd.DataFrame({
            'feature': self.df.drop('Class', axis=1).columns,
            'coefficient': abs(self.model.coef_[0])
        }).sort_values('coefficient', ascending=False).head(15)
        
        axes[1, 1].barh(feature_importance['feature'], feature_importance['coefficient'])
        axes[1, 1].set_title('Top 15 Feature Importance (|Coefficients|)')
        axes[1, 1].set_xlabel('|Coefficient|')
        
        plt.tight_layout()
        plt.show()
    
    def predict_fraud(self, transaction_data):
        """
        Predict if a transaction is fraudulent.
        
        Args:
            transaction_data (dict or pd.DataFrame): Transaction data
        
        Returns:
            dict: Prediction results
        """
        if isinstance(transaction_data, dict):
            transaction_data = pd.DataFrame([transaction_data])
        
        # Scale the data
        transaction_scaled = self.scaler.transform(transaction_data)
        
        # Make prediction
        prediction = self.model.predict(transaction_scaled)[0]
        probability = self.model.predict_proba(transaction_scaled)[0]
        
        return {
            'is_fraud': bool(prediction),
            'fraud_probability': probability[1],
            'normal_probability': probability[0],
            'risk_level': 'HIGH' if probability[1] > 0.8 else 'MEDIUM' if probability[1] > 0.5 else 'LOW'
        }
    
    def run_complete_analysis(self, dataset_path=None, balance_method='smote'):
        """
        Run the complete fraud detection analysis.
        
        Args:
            dataset_path (str): Path to the dataset
            balance_method (str): Method for handling imbalanced data
        """
        print("CREDIT CARD FRAUD DETECTION SYSTEM")
        print("="*50)
        
        # Set dataset path if provided
        if dataset_path:
            self.dataset_path = dataset_path
        
        # Load and explore data
        if not self.load_data():
            print("Using sample data for demonstration...")
        
        self.explore_data()
        
        # Preprocess data
        self.preprocess_data(balance_method=balance_method)
        
        # Train model
        self.train_model()
        
        # Evaluate model
        results = self.evaluate_model()
        
        # Example prediction
        print("\n" + "="*50)
        print("EXAMPLE PREDICTION")
        print("="*50)
        
        # Create a sample transaction for prediction
        sample_transaction = self.X_test.iloc[0:1]
        actual_label = self.y_test.iloc[0]
        
        prediction_result = self.predict_fraud(sample_transaction)
        
        print(f"Sample Transaction Analysis:")
        print(f"Actual label: {'Fraud' if actual_label else 'Normal'}")
        print(f"Predicted: {'Fraud' if prediction_result['is_fraud'] else 'Normal'}")
        print(f"Fraud probability: {prediction_result['fraud_probability']:.4f}")
        print(f"Risk level: {prediction_result['risk_level']}")
        
        return results

def main():
    """
    Main function to run the fraud detection system.
    """
    # Initialize the detector
    detector = CreditCardFraudDetector()
    
    # You can specify the path to the Kaggle dataset here
    # detector = CreditCardFraudDetector('path/to/creditcard.csv')
    
    # Run complete analysis
    results = detector.run_complete_analysis(balance_method='smote')
    
    print("\n" + "="*50)
    print("ANALYSIS COMPLETE")
    print("="*50)
    print("The fraud detection model has been trained and evaluated.")
    print("You can now use the model to predict fraud on new transactions.")

if __name__ == "__main__":
    main()