#AUTHOR: Abdul Muiz(2023-EE-162)
import numpy as np

# ----------------------------------------------------------------------
# Metrics: static methods for classification evaluation.
# All methods assume binary classification (0 = negative, 1 = positive).
# ----------------------------------------------------------------------
class Metrics:

    @staticmethod
    def accuracy(y_true, y_pred):
        """
        Accuracy = (TP + TN) / (TP + TN + FP + FN)   [Eq. 6]
        Overall fraction of correct predictions.
        """
        return np.mean(y_true == y_pred)

    @staticmethod
    def confusion_matrix(y_true, y_pred):
        """
        Return the four entries of a binary confusion matrix:
        TN, FP, FN, TP.

        Definitions:
        TP (True Positive)  = predicted 1 and true 1
        TN (True Negative)  = predicted 0 and true 0
        FP (False Positive) = predicted 1 and true 0
        FN (False Negative) = predicted 0 and true 1   [Eq. 7]
        """

        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))

        return tn, fp, fn, tp

    @staticmethod
    def precision(y_true, y_pred):
        """
        Precision = TP / (TP + FP)   [Eq. 8]
        Measures the proportion of positive predictions that are actually correct.
        Returns 0 if denominator is zero.
        """
        tn, fp, fn, tp = Metrics.confusion_matrix(y_true, y_pred)

        denominator = tp + fp

        if denominator == 0:
            return 0

        return tp / denominator

    @staticmethod
    def recall(y_true, y_pred):
        """
        Recall (Sensitivity) = TP / (TP + FN)   [Eq. 9]
        Measures the proportion of actual positives that are correctly identified.
        Returns 0 if denominator is zero.
        """
        tn, fp, fn, tp = Metrics.confusion_matrix(y_true, y_pred)

        denominator = tp + fn

        if denominator == 0:
            return 0

        return tp / denominator

    @staticmethod
    def specificity(y_true, y_pred):
        """
        Specificity = TN / (TN + FP)   [Eq. 10]
        Measures the proportion of actual negatives that are correctly identified.
        Returns 0 if denominator is zero.
        """
        tn, fp, fn, tp = Metrics.confusion_matrix(y_true, y_pred)

        denominator = tn + fp

        if denominator == 0:
            return 0

        return tn / denominator

    @staticmethod
    def f1_score(y_true, y_pred):
        """
        F1 Score = 2 * (Precision * Recall) / (Precision + Recall)   [Eq. 11]
        Harmonic mean of precision and recall.
        Returns 0 if the denominator is zero.
        """
        precision = Metrics.precision(y_true, y_pred)
        recall = Metrics.recall(y_true, y_pred)

        denominator = precision + recall

        if denominator == 0:
            return 0

        return 2 * (precision * recall) / denominator