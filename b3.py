import pandas as pd
import string
import numpy as np

def surname_to_vector(name):
    vec = np.zeros(len(chars))
    name = name.lower()
    for ch in name:
        if ch in char_to_idx:
            vec[char_to_idx[ch]] += 1
    return vec

df = pd.read_csv("surnames.csv", header=None)
df.columns = ["surname", "nationality"]
y = (df["nationality"] == "Russian").astype(int).values

chars = list(string.ascii_lowercase)

char_to_idx = {c: i for i, c in enumerate(chars)}

X = np.vstack(df["surname"].apply(surname_to_vector))

X_bias = np.hstack([np.ones((X.shape[0], 1)), X]) #bias column (x0)

# Transpose of matrix
X_T = X_bias.T

#matrix multiplication
XTX = X_T @ X_bias

#inverse matrix
XTX_inv = np.linalg.inv(XTX)

#matrix multiplication
XTy = X_T @ y

#compute weights
w = XTX_inv @ XTy

scores = X_bias @ w        # predicted values
y_pred = (scores >= 0.5).astype(int)   # convert to 0/1

accuracy = (y_pred == y).mean()
print("Training accuracy:", accuracy)

true_positives = ((y_pred == 1) & (y == 1)).sum()
predicted_positives = (y_pred == 1).sum()

precision = true_positives / predicted_positives
print("Training precision:", precision)

for i in range(len(chars)):
    print(chars[i], w[i + 1])

#calculates false positives
false_pos = df[(y_pred == 1) & (y == 0)]
print("\nNon-Russian misclassified as Russian:")
print(len(false_pos))
print(false_pos.head())

#calculates the false negatives.
false_neg = df[(y_pred == 0) & (y == 1)]
print("\nRussian misclassified as non-Russian:")
print(len(false_neg))
print(false_neg.head())


#right classifications
true_pos = df[(y_pred==1) & (y==1)]
print("\nCorrect classifications:")
print(len(true_pos))
print(true_pos.head())

# Test data
df_test = pd.read_csv("surnames-test.csv", header=None)
df_test.columns = ["surname", "nationality"]

# true label
y_test = (df_test["nationality"] == "Russian").astype(int).values

X_test = np.vstack(df_test["surname"].apply(surname_to_vector))

# add x0 column
X_test_bias = np.hstack([np.ones((X_test.shape[0], 1)), X_test])

#using our weights.
scores_test = X_test_bias @ w
y_test_pred = (scores_test >= 0.5).astype(int)

# test accuracy
test_accuracy = (y_test_pred == y_test).mean()
print("\nTest accuracy:", test_accuracy)

# test precision
test_true_positives = ((y_test_pred == 1) & (y_test == 1)).sum()
test_predicted_positives = (y_test_pred == 1).sum()

test_precision = test_true_positives / max(test_predicted_positives, 1)
print("Test precision:", test_precision)

# test false positives
test_false_pos = df_test[(y_test_pred == 1) & (y_test == 0)]
print("\nTest non-Russian misclassified as Russian:")
print(len(test_false_pos))

# test false negatives
test_false_neg = df_test[(y_test_pred == 0) & (y_test == 1)]
print("\nTest Russian misclassified as non-Russian:")
print(len(test_false_neg))








