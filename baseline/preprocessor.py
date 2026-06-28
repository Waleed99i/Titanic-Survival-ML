# AUTHOR : Muhammad Waleed Akram (2023-EE-165)

import pandas as pd
import numpy as np


# Preprocessor: handles missing values, encoding, and feature scaling
# for the Titanic dataset before feeding it to Logistic Regression.
class Preprocessor:
    def __init__(self):
        self.age_median = None
        self.embarked_mode = None
        self.fare_mean = None
        self.means = None     # for standardization
        self.stds = None    # for standardization

    def fit(self, df):
        # Calculate statistics for imputation
        """
        Learn imputation values from the training data:
        - median age
        - mode of embarked
        - mean fare
        These will be used to fill missing values in transform().
        """

        self.age_median = df['age'].median()
        self.embarked_mode = df['embarked'].mode()[0]
        self.fare_mean = df['fare'].mean()

        # For scaling, but we'll scale after imputation
        pass

    def transform(self, df):
        # Drop irrelevant columns
        """
        Apply the learned imputation and encoding to a dataframe.
        Drops non-predictive columns, fills missing values, and
        converts categorical variables to integers.
        Returns the feature matrix X and target vector y.
        """
         
        # Drop columns that are not used as predictors
        df = df.drop(['passengerid', 'name', 'ticket', 'cabin'], axis=1)

        # Fill missing values with precomputed statistics
        df['age'] = df['age'].fillna(self.age_median)
        df['embarked'] = df['embarked'].fillna(self.embarked_mode)
        df['fare'] = df['fare'].fillna(self.fare_mean)

        # Label encoding for categorical features        
        df['sex'] = df['sex'].map({'male': 0, 'female': 1})
        df['embarked'] = df['embarked'].map({'C': 0, 'Q': 1, 'S': 2})

        # Convert to numpy arrays
         # Separate features and target
        X = df.drop('survived', axis=1).values   # everything except 'survived'
        y = df['survived'].values                # only the 'survived' column

        return X, y

    def fit_transform(self, df):  # on training data
        """
        Fit the preprocessor on the training data, then transform it.
        After encoding, the features are standardized to zero mean and
        unit variance using the formula:   (X - mean) / std   [Eq. 7]
        The standardization parameters (mean, std) are stored for
        later use on the test set.
        """
        self.fit(df)
        X, y = self.transform(df)   # feature matrix X and the target vector y

        # Compute mean and standard deviation for each feature
        self.means = np.mean(X, axis=0)
        self.stds = np.std(X, axis=0)
        
        X_scaled = (X - self.means) / self.stds

        return X_scaled, y

    def transform_test(self, df):  # on test data
        """
        Transform the test set using the same imputation and encoding,
        then standardize with the means and stds learned from the
        training set.
        """
        X, y = self.transform(df)
        X_scaled = (X - self.means) / self.stds
        return X_scaled, y