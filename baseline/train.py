# AUTHOR : Muhammad Waleed Akram (2023-EE-165)

import pandas as pd
from preprocessor import Preprocessor
from logistic_regression import LogisticRegression

# Training script: loads the development dataset, preprocesses it,
# trains a Logistic Regression model, and reports the training accuracy

def main():
    # Load training data (80% of the original Titanic data)
    train_df = pd.read_csv('dev_df.csv')

    # Preprocess data: impute, encode, scale
    preprocessor = Preprocessor()
    X_train, y_train = preprocessor.fit_transform(train_df)

    # Instantiate and train the logistic regression model
    model = LogisticRegression(learning_rate=0.01, num_iterations=1000)
    model.fit(X_train, y_train)

    # Quick sanity check: compute accuracy on the training set
    print("Training completed.")
    y_train_pred = model.predict(X_train)
    train_accuracy = (y_train_pred == y_train).mean()
    print(f"Train accuracy: {train_accuracy:.4f}")

"""
(y_train_pred == y_train).mean()
lets say y_train_pred = [0, 1, 1, 0] and y_train = [0, 1, 0, 0]
(y_train_pred == y_train) will give us an array of booleans: [True, True, False, True]
When we call .mean() on this boolean array, it treats True as 1 and False as 0, so it calculates the mean as:
(1 + 1 + 0 + 1) / 4 = 3 / 4 = 0.75
This means that the model's predictions are correct 75% of the time
"""


if __name__ == "__main__":
    main()