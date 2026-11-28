# Categorical NB counts bins instead of assuming bell curves

import pandas as pd
import numpy as np
from sklearn.naive_bayes import CategoricalNB
from fcbf import discretize_table, fcbf
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import time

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

# turn bins into category numbers
def encode_categories(train_bin, test_bin):
    # renumbers every column as 0, 1, 2, ... using the values in train
    train_codes = pd.DataFrame(index = train_bin.index)
    test_codes = pd.DataFrame(index = test_bin.index)
    n_categories = {}

    for col in train_bin.columns:
        # smallest to largest
        values = sorted(train_bin[col].unique())

        # give each value a number
        value_to_code = {}
        for i in range(len(values)):
            value_to_code[values[i]] = i

        train_codes[col] = train_bin[col].map(value_to_code)

        # a test value is never seen in train, it gets one extra unseen code
        unseen_code = len(values)
        test_mapped = test_bin[col].map(value_to_code)
        unseen_count = test_mapped.isna().sum()
        if unseen_count > 0:
            print("  unseen in test:", col, unseen_count, "rows")
        test_codes[col] = test_mapped.fillna(unseen_code).astype(int)

        # how many categories this column has, including the unseen one
        n_categories[col] = len(values) + 1

    return train_codes, test_codes, n_categories


print("All classes:")
x_train_code, x_test_code, n_cat = encode_categories(x_train_bin, x_test_bin)
print("TCP only:")
x_train_tcp_code, x_test_tcp_code, n_cat_tcp = encode_categories(x_train_tcp_bin, x_test_tcp_bin)

print("sttl values in train:", sorted(x_train_bin["sttl"].unique()))
print("sttl codes in train:", sorted(x_train_code["sttl"].unique()))
print("smallest code:", x_train_code.min().min(), "| largest code:", x_train_code.max().max())
print(x_train_code[["sbytes", "dur", "sttl", "state_FIN"]].head(3))

# how many categories each column has
min_cats = []
for col in x_train_code.columns:
    min_cats.append(n_cat[col])

# model d
model_d = CategoricalNB(min_categories = min_cats)
start = time.perf_counter()
model_d.fit(x_train_code, y_train)
fit_time_d = time.perf_counter() - start
pred_d = model_d.predict(x_test_code)

print("Model d: all 4 classes")
print("Accuracy:", round(accuracy_score(y_test, pred_d), 4))
print("Macro F1:", round(f1_score(y_test, pred_d, average = "macro"), 4))
print(confusion_matrix(y_test, pred_d, labels = ["dns", "http", "smtp", "ftp"]))

# model d TCP only
min_cats_tcp = []
for col in x_train_tcp_code.columns:
    min_cats_tcp.append(n_cat_tcp[col])

model_d_tcp = CategoricalNB(min_categories = min_cats_tcp)
start = time.perf_counter()
model_d_tcp.fit(x_train_tcp_code, y_train_tcp)
fit_time_d_tcp = time.perf_counter() - start
pred_d_tcp = model_d_tcp.predict(x_test_tcp_code)

print("Model d: tcp only")
print("Accuracy:", round(accuracy_score(y_test_tcp, pred_d_tcp), 4))
print("Macro F1:", round(f1_score(y_test_tcp, pred_d_tcp, average = "macro"), 4))
print(confusion_matrix(y_test_tcp, pred_d_tcp, labels = ["http", "smtp", "ftp"]))
