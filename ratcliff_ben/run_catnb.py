# Categorical NB counts bins instead of assuming bell curves

import pandas as pd
import numpy as np
from sklearn.naive_bayes import CategoricalNB
from fcbf import discretize_table, fcbf
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

# splits the features into x and y
y_train = train["service"]
x_train = train.drop(columns = ["service"])
y_test = test["service"]
x_test = test.drop(columns = ["service"])

# encode the text columns
x_train = pd.get_dummies(x_train, columns = ["proto", "state"])
x_test = pd.get_dummies(x_test, columns = ["proto", "state"])
x_test = x_test.reindex(columns = x_train.columns, fill_value = 0)

# tcp only, dns not included
tcp_train = y_train != "dns"
x_train_tcp = x_train[tcp_train]
y_train_tcp = y_train[tcp_train]

tcp_test = y_test != "dns"
x_test_tcp = x_test[tcp_test]
y_test_tcp = y_test[tcp_test]

# the proto column gets dropped because every row is tcp
proto_cols = []
for col in x_train_tcp.columns:
    if col.startswith("proto_"):
        proto_cols.append(col)

x_train_tcp = x_train_tcp.drop(columns = proto_cols)
x_test_tcp = x_test_tcp.drop(columns = proto_cols)

print("x_train:", x_train.shape)
print("x_test:", x_test.shape)
print("x_train_tcp:", x_train_tcp.shape)
print("x_test_tcp:", x_test_tcp.shape)

# bin edges are learned from train only, then the same edges are used on test
x_train_bin, x_test_bin = discretize_table(x_train, x_test)
x_train_tcp_bin, x_test_tcp_bin = discretize_table(x_train_tcp, x_test_tcp)

print("binned train:", x_train_bin.shape)
print("binned test:", x_test_bin.shape)
print("binned train tcp:", x_train_tcp_bin.shape)
print("binned test tcp:", x_test_tcp_bin.shape)

# most different values any single column has
print("Max values in a column:", x_train_bin.nunique().max())

# used so that no test value should fall outside every bin
print("Missing values in test:", x_test_bin.isna().sum().sum(), x_test_tcp_bin.isna().sum().sum())

print(x_train_bin[["sbytes", "dur", "sttl", "state_FIN"]].head(3))
