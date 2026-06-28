#AUTHOR: Abdul Muiz(2023-EE-162)
import pandas as pd
import numpy as np

# ----------------------------------------------------------------------
# TitanicPreprocessor: prepares the dataset for modelling.
# Drops irrelevant columns, imputes missing values with median/mode,
# and encodes categorical variables as integers (label encoding).
# --------------------------------------------------------------------
class TitanicPreprocessor:
    def __init__(self):
        self.numeric_columns = []
        self.categorical_columns = []
        self.fill_values = {}
        self.category_maps = {}


    def fit(self, df):
        """
        Learn preprocessing parameters from the training data:
        - which columns are numeric / categorical
        - median for each numeric column (for imputation)
        - mode for each categorical column (for imputation)
        - mapping of categorical values to integer indices
        """
        df = df.copy()
        # Drop columns not used in modelling
        drop_cols = ["name", "ticket", "cabin"]
        for col in drop_cols:
            if col in df.columns:
                df.drop(columns=col, inplace=True)

        # Separate features from target if present
        if "survived" in df.columns:
            feature_df = df.drop(columns=["survived"])
        else:
            feature_df = df

        # Identify column types
        self.numeric_columns = feature_df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_columns = feature_df.select_dtypes(exclude=[np.number]).columns.tolist()

        # Compute fill values (median for numeric, mode for categorical)
        for col in self.numeric_columns:
            self.fill_values[col] = feature_df[col].median()

        for col in self.categorical_columns:
            mode_value = feature_df[col].mode()[0]
            self.fill_values[col] = mode_value

            # Build a label encoding map for each categorical column
            categories = sorted(feature_df[col].fillna(mode_value).unique())
            self.category_maps[col] = {
                category: idx for idx, category in enumerate(categories)
            }

    def transform(self, df):
        """
        Apply the learned preprocessing to a DataFrame:
        drop columns, fill missing values, encode categories.
        """
        df = df.copy()

        drop_cols = ["name", "ticket", "cabin"]
        for col in drop_cols:
            if col in df.columns:
                df.drop(columns=col, inplace=True)
        
        # Fill missing values with precomputed medians/modes
        for col, value in self.fill_values.items():
            if col in df.columns:
                df[col] = df[col].fillna(value)

        # Map categorical values to integers using the learned mapping
        for col in self.categorical_columns:
            if col in df.columns:
                mapping = self.category_maps[col]
                df[col] = df[col].map(lambda x: mapping.get(x, -1))

        return df

    def fit_transform(self, df):
        """Convenience method to fit and then transform in one step."""
        self.fit(df)
        return self.transform(df)
