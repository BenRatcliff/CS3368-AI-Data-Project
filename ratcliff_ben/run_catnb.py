# Categorical NB counts bins instead of assuming bell curves
import pandas as pd
import numpy as np
from sklearn.naive_bayes import CategoricalNB
from fcbf import discretize_table, fcbf
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import time
import os
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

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

# FCBF picks features using the binned train data only
start = time.perf_counter()
selected_e, scores_e = fcbf(x_train_bin, y_train)
fcbf_time = time.perf_counter() - start
print("FCBF selected (all classes):", selected_e)

# category counts for just the selected columns
min_cats_e = []
for col in selected_e:
    min_cats_e.append(n_cat[col])

model_e = CategoricalNB(min_categories = min_cats_e)
start = time.perf_counter()
model_e.fit(x_train_code[selected_e], y_train)
fit_time_e = time.perf_counter() - start
pred_e = model_e.predict(x_test_code[selected_e])

print("Model e: all 4 classes")
print("Accuracy:", round(accuracy_score(y_test, pred_e), 4))
print("Macro F1:", round(f1_score(y_test, pred_e, average = "macro"), 4))
print(confusion_matrix(y_test, pred_e, labels = ["dns", "http", "smtp", "ftp"]))

# model e
start = time.perf_counter()
selected_e_tcp, scores_e_tcp = fcbf(x_train_tcp_bin, y_train_tcp)
fcbf_time_tcp = time.perf_counter() - start
print("FCBF selected (tcp only):", selected_e_tcp)

min_cats_e_tcp = []
for col in selected_e_tcp:
    min_cats_e_tcp.append(n_cat_tcp[col])

model_e_tcp = CategoricalNB(min_categories = min_cats_e_tcp)
start = time.perf_counter()
model_e_tcp.fit(x_train_tcp_code[selected_e_tcp], y_train_tcp)
fit_time_e_tcp = time.perf_counter() - start
pred_e_tcp = model_e_tcp.predict(x_test_tcp_code[selected_e_tcp])

print("Model e: tcp only")
print("Accuracy:", round(accuracy_score(y_test_tcp, pred_e_tcp), 4))
print("Macro F1:", round(f1_score(y_test_tcp, pred_e_tcp, average = "macro"), 4))
print(confusion_matrix(y_test_tcp, pred_e_tcp, labels = ["http", "smtp", "ftp"]))

# results summary + charts
results = []

def add_result(model_name, dataset, y_true, y_pred, fit_seconds, n_features):
    # print the per class report and save one row for the results table
    print(model_name, "|", dataset)
    print(classification_report(y_true, y_pred, zero_division = 0))

    row = {}
    row["model"] = model_name
    row["dataset"] = dataset
    row["features"] = n_features
    row["accuracy"] = round(accuracy_score(y_true, y_pred), 4)
    row["macro_f1"] = round(f1_score(y_true, y_pred, average = "macro", zero_division = 0), 4)
    for service in ["dns", "http", "smtp", "ftp"]:
        if service in list(y_true):
            row["f1_" + service] = round(f1_score(y_true, y_pred, labels = [service], average = "macro", zero_division = 0), 4)
        else:
            row["f1_" + service] = ""
    row["fit_seconds"] = round(fit_seconds, 4)
    results.append(row)


add_result("D: CategoricalNB", "all classes", y_test, pred_d, fit_time_d, x_train_code.shape[1])
add_result("E: CategoricalNB + FCBF", "all classes", y_test, pred_e, fcbf_time + fit_time_e, len(selected_e))
add_result("D: CategoricalNB", "tcp only", y_test_tcp, pred_d_tcp, fit_time_d_tcp, x_train_tcp_code.shape[1])
add_result("E: CategoricalNB + FCBF", "tcp only", y_test_tcp, pred_e_tcp, fcbf_time_tcp + fit_time_e_tcp, len(selected_e_tcp))

# interim results (baseline, A, B, C) were saved by run_nb.py, so read them instead of rerunning
results_folder = "results/naive_bayes"
interim_table = pd.read_csv(results_folder + "/results.csv") # run run_nb.py first, run_catnb.py reads the interim results it saves
final_table = pd.DataFrame(results)
all_results = pd.concat([interim_table, final_table], ignore_index = True)
print(all_results)

os.makedirs(results_folder, exist_ok = True)
all_results.to_csv(results_folder + "/final_results.csv", index = False)

model_names = ["Majority baseline", "A: raw", "B: log", "C: FCBF + log", "D: CategoricalNB", "E: CategoricalNB + FCBF"]
short_names = ["Baseline", "A: raw", "B: log", "C: FCBF\n+ log", "D: CatNB", "E: CatNB\n+ FCBF"]
all_scores = []
tcp_scores = []
for name in model_names:
    for i in range(len(all_results)):
        row = all_results.iloc[i]
        if row["model"] == name and row["dataset"] == "all classes":
            all_scores.append(row["macro_f1"])
        if row["model"] == name and row["dataset"] == "tcp only":
            tcp_scores.append(row["macro_f1"])

positions = np.arange(len(model_names))
width = 0.40

fig, ax = plt.subplots(figsize = (12, 6.5))
bars_all = ax.bar(positions - width / 2, all_scores, width, label = "All 4 classes", color = "#098eb7")
bars_tcp = ax.bar(positions + width / 2, tcp_scores, width, label = "TCP only (no DNS)", color = "#09b731")

# write each score on top of its bar
for bar in list(bars_all) + list(bars_tcp):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
            f"{bar.get_height():.2f}", ha = "center", fontsize = 14)

ax.set_title("Naive Bayes models: macro F1 on the UNSW-NB15 test set", fontsize = 20)
ax.set_xlabel("Model (A to C interim, D and E final)", fontsize = 18)
ax.set_ylabel("Macro F1 (higher score is better)", fontsize = 18)
ax.set_xticks(positions)
ax.set_xticklabels(short_names, fontsize = 16)
ax.set_ylim(0, 1.12)
ax.tick_params(axis = "y", labelsize = 16)
ax.legend(fontsize = 16, loc = "upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis = "y", alpha = 0.3)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(results_folder + "/final_macro_f1.png", dpi = 200)
print("Saved results to", results_folder)
