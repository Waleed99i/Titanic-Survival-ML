#AUTHOR: Abdul Muiz(2023-EE-162)
import pandas as pd
import numpy as np

from preprocess import TitanicPreprocessor
from random_forest import RandomForest
from metrics import Metrics


np.random.seed(42)


def main():
    #Load Data
    train_df = pd.read_csv("dev_df.csv")
    test_df = pd.read_csv("test_df.csv")
    
    #Preprocessing stage
    preprocessor = TitanicPreprocessor()

    train_df = preprocessor.fit_transform(train_df)
    test_df = preprocessor.transform(test_df)

    X_train = train_df.drop(columns=["survived"]).values
    y_train = train_df["survived"].values

    X_test = test_df.drop(columns=["survived"]).values
    y_test = test_df["survived"].values

    #training stage
    model = RandomForest(
        n_estimators=20,
        max_depth=8,
        min_samples_split=4
    )

    model.fit(X_train, y_train)

    #Metrics Stage
    predictions = model.predict(X_test)
    accuracy = Metrics.accuracy(y_test, predictions)
    precision = Metrics.precision(y_test, predictions)
    recall = Metrics.recall(y_test, predictions)
    specificity = Metrics.specificity(y_test, predictions)
    f1 = Metrics.f1_score(y_test, predictions)

    tn, fp, fn, tp = Metrics.confusion_matrix(y_test, predictions)

    #Results stage
    print("===== RESULTS =====")
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1 Score:    {f1:.4f}")

    print("\nConfusion Matrix:")
    print(f"TN: {tn}  FP: {fp}")
    print(f"FN: {fn}  TP: {tp}")

    #saving predictions
    output = pd.DataFrame({
        "Prediction": predictions
    })

    output.to_csv("predictions.csv", index=False)

    print("Predictions saved to predictions.csv")

if __name__ == "__main__":
    main()