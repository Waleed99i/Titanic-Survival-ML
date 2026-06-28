#AUTHOR: Abdul Muiz(2023-EE-162)
import numpy as np


# ----------------------------------------------------------------------
# A Decision Tree that learns from data.
# It asks yes/no questions about features to separate the data into
# groups that are as "pure" as possible (mostly one class).
# ----------------------------------------------------------------------
class DecisionTree:
    def __init__(self, max_depth=10, min_samples_split=2, max_features=None):
        """
        Settings for the tree:
        - max_depth: how deep the tree can grow (stops over‑growing)
        - min_samples_split: a node won't split if it has fewer than this many examples
        - max_features: how many features to consider when finding a split
          (if left blank, it uses all features)
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.tree = None# This will hold the whole tree structure

    def fit(self, X, y):
        """
        Train the tree using the feature matrix X and labels y.
        We count how many different classes we have and start growing the tree.
        """
        self.n_classes = len(np.unique(y))
        self.n_features = X.shape[1] # how many input columns we have

        # If user didn't set max_features, default to using all of them
        if self.max_features is None:
            self.max_features = self.n_features

        self.tree = self._grow_tree(X, y)# build the whole tree

    def predict(self, X):
        """Make a prediction for every row in X by walking down the tree."""
        return np.array([self._predict_row(row, self.tree) for row in X])

    def _gini(self, y):
        """
        Measure how "mixed" the labels in y are.
        0 = perfectly pure (all same class), higher values = more mixed.

        Formula: 1 – sum( proportion_of_each_class² )
        """
        m = len(y)
        if m == 0:
            return 0

        # Count how many times each class appears
        classes, counts = np.unique(y, return_counts=True)
        probabilities = counts / m# turn counts into fractions

        return 1 - np.sum(probabilities ** 2)

    def _best_split(self, X, y):
        """
        Try different ways to split the data and pick the one that
        makes the two resulting groups as pure as possible.

        We look at a random subset of features (max_features of them)
        and every possible threshold for each.
        """
        m, n = X.shape

        if m <= 1:# can't split a single example
            return None, None
        
        # Pick a random set of feature indices (column numbers) to examine
        feature_indices = np.random.choice(
            n,
            self.max_features,
            replace=False
        )

        best_gini = float("inf")# start with the worst possible purity
        best_feature = None
        best_threshold = None

        # Loop over the chosen features
        for feature in feature_indices:
            # All unique values of this feature – we'll try each as a cut point
            thresholds = np.unique(X[:, feature])

            for threshold in thresholds:
                # Split the data: left = feature <= threshold, right = > threshold
                left_mask = X[:, feature] <= threshold
                right_mask = X[:, feature] > threshold

                y_left = y[left_mask]
                y_right = y[right_mask]

                # We need both sides to contain at least one example
                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                # Calculate impurity of each side
                gini_left = self._gini(y_left)
                gini_right = self._gini(y_right)

                # Combine them into a weighted average (bigger groups count more)
                weighted_gini = (
                    len(y_left) * gini_left +
                    len(y_right) * gini_right
                ) / m

                # Keep the split that gives the smallest weighted impurity
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold

    def _grow_tree(self, X, y, depth=0):
        """
        Recursively build the tree.
        If we can split further (depth ok, enough samples, not already pure),
        we find the best split and create two child nodes.
        Otherwise we create a leaf node that just predicts the most common class.
        """
        # Find out which class appears most often – this is our leaf prediction
        num_samples_per_class = [np.sum(y == i) for i in range(self.n_classes)]
        predicted_class = np.argmax(num_samples_per_class)

        node = {
            "predicted_class": predicted_class
        }

        # Check the three stopping rules
        if (
            depth < self.max_depth and                  # not too deep
            len(y) >= self.min_samples_split and        # enough data
            len(np.unique(y)) > 1                       # labels are not all the same
        ):
            feature, threshold = self._best_split(X, y)
            
            if feature is not None:# a valid split was found
                left_mask = X[:, feature] <= threshold
                right_mask = X[:, feature] > threshold

                node["feature"] = feature
                node["threshold"] = threshold
                
                # Build the two subtrees
                node["left"] = self._grow_tree(
                    X[left_mask],
                    y[left_mask],
                    depth + 1
                )
                node["right"] = self._grow_tree(
                    X[right_mask],
                    y[right_mask],
                    depth + 1
                )

        return node

    def _predict_row(self, row, node):
        """
        Follow the tree for one single row.
        If we are at a leaf, return the stored prediction.
        Otherwise, check the feature against the threshold and go left or right.
        """
        # A leaf node has no 'feature' key

        if "feature" not in node:
            return node["predicted_class"]

        if row[node["feature"]] <= node["threshold"]:
            return self._predict_row(row, node["left"])
        else:
            return self._predict_row(row, node["right"])