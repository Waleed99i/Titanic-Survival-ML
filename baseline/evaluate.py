# AUTHOR : Muhammad Waleed Akram (2023-EE-165)

import pandas as pd
import numpy as np
from preprocessor import Preprocessor
from logistic_regression import LogisticRegression

# Evaluation script: preprocesses both train and test sets, trains the
# model on the training set, and computes several metrics on the test set.
def calculate_metrics(y_true, y_pred):
    """
    Compute classification metrics from true and predicted labels.
    Equations:
    Accuracy  = (TP+TN)/(TP+TN+FP+FN)   [Eq. 8]
    Precision = TP/(TP+FP)             [Eq. 9]
    Recall(Sensitivity)    = TP/(TP+FN)             [Eq. 10]
    F1 Score  = 2 * P * R / (P + R)    [Eq. 11]  P is Precision and R is Recall
    Returns: accuracy, precision, recall, f1.
    """
    accuracy = np.mean(y_true == y_pred)   # [Eq. 8]
    # Using np.mean(y_true == y_pred) gives the same result as the
    # (TP+TN)/(TP+TN+FP+FN) formula. Example: y_true = [1,0,1,1],
    # y_pred = [1,0,0,1] -> matches = 3 out of 4 -> accuracy = 3/4 = 0.75.
    # Matching with the one computed by formula : TP=2, TN=1, FP=0, FN=1 -> (TP+TN)/(TP+TN+FP+FN)=3/4=0.75

    # True positives, false positives, false negatives
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0       # [Eq. 9]
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0           # [Eq. 10]
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0   # [Eq. 11]
    """
    F1 Score is simply the harmonic mean of Precision and Recall.
    F1 is useful because it balances precision and recall into a single score.
    Example: Model A => TP=8, FP=2, FN=10 -> precision=8/10=0.8, recall=8/18≈0.444 -> F1≈0.571.
             Model B => TP=5, FP=5, FN=3  -> precision=5/10=0.5, recall=5/8=0.625  -> F1≈0.556.
    Even though A has higher precision, F1 shows the overall trade-off between precision and recall.
    """
    return accuracy, precision, recall, f1

"""
Accuracy : how much overall prediction (both survived and not survived) is correct. 
Precision : how much of the predicted survived are actually survived.
Recall : how much of the actual survived are correctly predicted as survived.
F1 Score : harmonic mean of precision and recall, gives a single metric that balances both.
"""



def main():
    # Load both datasets
    train_df = pd.read_csv('dev_df.csv')
    test_df = pd.read_csv('test_df.csv')

    # Preprocess training data (fit and transform)
    preprocessor = Preprocessor()
    X_train, y_train = preprocessor.fit_transform(train_df)

    # Train a fresh model
    model = LogisticRegression(learning_rate=0.01, num_iterations=1000)
    model.fit(X_train, y_train)

    # Preprocess test data using the same scaler/encoder from training
    X_test, y_test = preprocessor.transform_test(test_df)

    # Predict on test set
    y_pred = model.predict(X_test)

    # Compute evaluation metrics
    accuracy, precision, recall, f1 = calculate_metrics(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

if __name__ == "__main__":
    main()