#AUTHOR: Abdul Muiz(2023-EE-162)
import numpy as np
from decision_tree import DecisionTree


# ----------------------------------------------------------------------
# A Random Forest: a collection of decision trees.
# Each tree sees a slightly different random sample of the data,
# and at each split it only looks at a random subset of features.
# The final prediction is a majority vote among all the trees.
# ----------------------------------------------------------------------
class RandomForest:
    def __init__(
        self,
        n_estimators=10,
        max_depth=10,
        min_samples_split=2,
        max_features=None
    ):
        # How many trees to build
        """
        - n_estimators: number of trees in the forest
        - max_depth, min_samples_split: passed to each DecisionTree
        - max_features: if None, defaults to sqrt(n_features) per tree
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = []

    def _bootstrap_sample(self, X, y):
        """
        Generate a bootstrap sample (random sampling with replacement)
        of the same size as the original dataset.

        Bootstrap sampling ensures each tree is trained on a different
        subset of the data, reducing variance.
        """
        n_samples = X.shape[0]

        indices = np.random.choice(
            n_samples,
            size=n_samples,
            replace=True
        )

        return X[indices], y[indices]

    def fit(self, X, y):
        """Train the forest by creating and fitting each decision tree."""
        self.trees = []

        n_features = X.shape[1]

        # By default, use sqrt(n_features) as the number of features per split
        if self.max_features is None:
            max_features = int(np.sqrt(n_features))
        else:
            max_features = self.max_features

        for _ in range(self.n_estimators):
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_features
            )
            # Create a bootstrap sample for this tree
            X_sample, y_sample = self._bootstrap_sample(X, y)

            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):
        """
        Predict class labels by majority voting among all trees.

        For each sample, the predicted class is the one that appears
        most frequently across the tree predictions.   [Eq. 5]
        """
        # Collect predictions from all trees: shape (n_trees, n_samples)
        tree_predictions = np.array([
            tree.predict(X) for tree in self.trees
        ])

        # Rearrange to (n_samples, n_trees) so we can vote row by row
        tree_predictions = np.swapaxes(tree_predictions, 0, 1)

        predictions = []

        for preds in tree_predictions:
            # Count how often each class appears among the trees
            values, counts = np.unique(preds, return_counts=True)
            # Take the class with the highest count
            predictions.append(values[np.argmax(counts)])

        return np.array(predictions)