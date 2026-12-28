"""Run the whole analysis, save the results as CSV and draw the README graphs.

    pip install -r requirements.txt
    python3 analysis.py
"""
import pathlib, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=RuntimeWarning)   # harmless numpy matmul warnings on macOS
ROOT = pathlib.Path(__file__).resolve().parent
SEED = 42
SET_A = ["studytime", "absences"]
SET_B = SET_A + ["activities"]

# ---------------------------------------------------------------- models
def build(features, model, scale):
    """All preprocessing sits in a pipeline, so it only ever learns from training data."""
    numeric = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    parts = [("num", Pipeline(numeric), SET_A)]
    if "activities" in features:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore"))]), ["activities"]))
    return Pipeline([("prep", ColumnTransformer(parts)), ("model", model)])

def logistic(): return LogisticRegression(C=1, max_iter=2000)
def tree(): return DecisionTreeClassifier(max_depth=3, random_state=SEED)
SPECS = {"Logistic A": (SET_A, logistic, True), "Logistic B": (SET_B, logistic, True),
         "Tree A": (SET_A, tree, False), "Tree B": (SET_B, tree, False)}

students = pd.read_csv(ROOT / "data" / "student-mat.csv")
X, y = students[SET_B], (students["pass"] == "yes").astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
models = {n: build(f, m(), s).fit(X_train[f], y_train) for n, (f, m, s) in SPECS.items()}
pred = {n: models[n].predict(X_test[SPECS[n][0]]) for n in SPECS}
pred["Always pass"] = np.ones(len(y_test), dtype=int)

# ---------------------------------------------------------------- results
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows = []
for n, p in pred.items():
    cm = confusion_matrix(y_test, p)
    cv = cross_val_score(build(SPECS[n][0], SPECS[n][1](), SPECS[n][2]), X_train[SPECS[n][0]], y_train, cv=folds, scoring="f1").mean() if n in SPECS else np.nan
    rows.append([n, accuracy_score(y_test, p), f1_score(y_test, p), cv, cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]])
scores = pd.DataFrame(rows, columns=["model", "test_accuracy", "test_f1", "cv_f1", "fail_called_fail", "fail_called_pass", "pass_called_fail", "pass_called_pass"])

rng, truth, gaps = np.random.default_rng(SEED), y_test.to_numpy(), []
for a, b in (("Logistic A", "Logistic B"), ("Tree A", "Tree B")):
    d = []
    for _ in range(2000):
        i = rng.integers(0, len(truth), len(truth))
        d.append(f1_score(truth[i], pred[b][i]) - f1_score(truth[i], pred[a][i]))
    gaps.append([f"{b} minus {a}", *np.percentile(d, [2.5, 97.5])])
gaps = pd.DataFrame(gaps, columns=["comparison", "ci_low", "ci_high"])

both_wrong = (pred["Logistic B"] != truth) & (pred["Tree B"] != truth)
row = X_test.index[both_wrong][0]                      # first student, in test order, that both models got wrong
before = X_test.loc[[row]]; after = before.assign(activities="yes")
flip = pd.DataFrame([[n, models[n].predict_proba(before)[0, 1], models[n].predict_proba(after)[0, 1]] for n in ("Logistic B", "Tree B")],
                    columns=["model", "p_pass_before", "p_pass_after"])
flip["change"] = flip.p_pass_after - flip.p_pass_before

for name, table in (("scores", scores), ("bootstrap_f1_gap", gaps), ("activities_flip", flip)):
    table.round(4).to_csv(ROOT / "results" / f"{name}.csv", index=False); print(f"\n{name}\n{table.round(4).to_string(index=False)}")
print("\nstudent", students.loc[row, "student ID"], before.to_dict("records")[0], "| wrong in both:", both_wrong.sum())
groups = students.assign(activities=students.activities.fillna("unknown"), p=y).groupby("activities").p.agg(["mean", "count"]).loc[["yes", "no", "unknown"]]
print("\npass rate by activities\n", groups.round(3))
coef = pd.Series(models["Logistic B"]["model"].coef_[0], models["Logistic B"]["prep"].get_feature_names_out()); print("\n", coef.round(4))
t = models["Tree B"]["model"].tree_; names = models["Tree B"]["prep"].get_feature_names_out()
def walk(i, d=0):
    v = t.value[i][0]; tag = f"n={t.n_node_samples[i]} P(pass)={v[1]/v.sum():.3f}"
    if t.children_left[i] < 0: print("  " * d + "leaf", tag); return
    print("  " * d + f"{names[t.feature[i]]} <= {t.threshold[i]:.2f}", tag); walk(t.children_left[i], d + 1); walk(t.children_right[i], d + 1)
walk(0)

# ---------------------------------------------------------------- graphs
INK, SOFT, GRID, BLUE, ORANGE, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#b8b8b8"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titlesize": 13, "axes.titlepad": 12, "savefig.dpi": 180})
def save(fig, name): fig.savefig(ROOT / "images" / name, bbox_inches="tight", pad_inches=0.25, facecolor="white"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True); fig.subplots_adjust(wspace=0.12)
for ax, col, title in zip(axes, ("test_accuracy", "test_f1"), ("Accuracy on the test set", "F1 score on the test set")):
    ax.barh(scores.model, scores[col], color=[BLUE] * 4 + [GREY], height=0.6)
    for i, v in enumerate(scores[col]): ax.text(v - 0.015, i, f"{v:.3f}", va="center", ha="right", color="white" if i < 4 else INK)
    ax.axvline(scores[col].iloc[-1], color=INK, lw=1, ls=(0, (4, 3))); ax.set(xlim=(0, 1), title=title); ax.grid(axis="y", visible=False)
axes[0].invert_yaxis(); save(fig, "scores.png")

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7)); fig.subplots_adjust(wspace=0.35)
for ax, n in zip(axes, ("Logistic B", "Tree B")):
    cm = confusion_matrix(y_test, pred[n]); ax.imshow(cm, cmap="Blues", vmin=0, vmax=110); ax.grid(False)
    for i in range(2):
        for j in range(2): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=20, color="white" if cm[i, j] > 60 else INK)
    ax.set_xticks([0, 1], ["Predicted fail", "Predicted pass"]); ax.set_yticks([0, 1], ["Failed", "Passed"]); ax.set_title(n); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
save(fig, "confusion.png")

fig, ax = plt.subplots(figsize=(6.6, 3.4))
ax.barh(["Does activities", "Does not", "Left blank"], groups["mean"] * 100, color=[BLUE, BLUE, GREY], height=0.58)
for i, (m, c) in enumerate(groups.to_numpy()): ax.text(m * 100 + 1.2, i, f"{m*100:.0f}%  of {int(c)}", va="center")
ax.invert_yaxis(); ax.set(xlim=(0, 100), xlabel="students who passed (%)", title="Pass rate by activities, all 395 students"); ax.grid(axis="y", visible=False); save(fig, "pass_rate.png")

fig, ax = plt.subplots(figsize=(6.6, 3.8))
for (n, b, a, c), col in zip(flip.itertuples(index=False), (BLUE, ORANGE)):
    ax.plot([0, 1], [b, a], color=col, lw=2, marker="o", ms=9, mec="white", mew=1.5)
    ax.text(-0.05, b, f"{b:.2f}", ha="right", va="center"); ax.text(1.05, a, f"{a:.2f}  {n} ({c:+.2f})", va="center")
ax.set_xticks([0, 1], ["activities = no\n(real value)", "activities = yes\n(changed)"]); ax.set(xlim=(-0.3, 1.9), ylim=(0.5, 1), ylabel="predicted chance of passing", title="Changing one answer for one student"); ax.grid(axis="x", visible=False)
save(fig, "what_if.png")
