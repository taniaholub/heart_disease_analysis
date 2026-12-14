"""
train_pipeline.py - навчання, порівняння та збереження моделей діагностики ССЗ
"""
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", palette="pastel")
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"

RANDOM_STATE = 42
FINAL_MODEL = "Logistic Regression"  # обрано за якістю та інтерпретовністю коефіцієнтів
TARGET_RECALL = 0.85                 # правило вибору порога на навчальній вибірці
MODEL_PATH = Path("models/best_heart_model.joblib")
Path("models").mkdir(exist_ok=True)
Path("plots").mkdir(exist_ok=True)

PINK, BLUE = "#F1948A", "#85C1E9"


def save_fig(fig, name):
    fig.savefig(f"plots/{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 1. Дані
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
LOCAL_FALLBACK = Path("data/processed.cleveland.data")
COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

try:
    df = pd.read_csv(UCI_URL, names=COLUMNS, na_values="?")
    print("Дані завантажено з репозиторію UCI.")
except Exception:
    df = pd.read_csv(LOCAL_FALLBACK, names=COLUMNS, na_values="?")
    print("Дані завантажено з локального файлу data/processed.cleveland.data.")

print("\nРозподіл вихідної змінної num (0-4):")
print(df["num"].value_counts().sort_index())

df["target"] = (df["num"] > 0).astype(int)
df = df.drop(columns=["num"])

print(f"\nРозмірність датасету: {df.shape[0]} записів, {df.shape[1] - 1} ознак")
miss = df.isnull().sum()
print("\nПропуски у даних:")
print(miss[miss > 0])
print("\nБаланс класів (0 - Норма, 1 - Ризик ССЗ):")
print(pd.concat([df["target"].value_counts(), df["target"].value_counts(normalize=True).round(4)], axis=1))

# ------------------------------------------- 2. Таблиця 3.1: описова статистика та IQR
rows = []
for col in ["age", "trestbps", "chol", "thalach", "oldpeak"]:
    s = df[col]
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    rows.append({
        "Ознака": col,
        "Середнє ± SD": f"{s.mean():.2f} ± {s.std():.2f}",
        "Дисперсія": round(s.var(), 1),
        "Мін; Макс": f"{s.min():g}; {s.max():g}",
        "Медіана (IQR)": f"{s.median():.1f} ({iqr:.1f})",
        "Межі IQR": f"[{lo:.1f}; {hi:.1f}]",
        "Викидів": int(((s < lo) | (s > hi)).sum()),
    })
print("\n=== Таблиця 3.1. Описова статистика та викиди (IQR) ===")
print(pd.DataFrame(rows).to_string(index=False))

# ------------------------------------------------------------ 3. EDA-рисунки
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
pal = [BLUE, PINK]
sns.countplot(data=df, x="target", hue="target", palette=pal, legend=False, ax=axes[0, 0])
axes[0, 0].set_title("Розподіл цільової змінної (0: Норма, 1: Ризик ССЗ)")
axes[0, 0].set_xticks([0, 1])
axes[0, 0].set_xticklabels(["Норма (0)", "Ризик ССЗ (1)"])
sns.histplot(data=df, x="age", hue="target", kde=True, palette=pal, ax=axes[0, 1])
axes[0, 1].set_title("Віковий розподіл пацієнтів за наявністю ССЗ")
sns.boxplot(data=df, x="target", y="thalach", hue="target", palette=["#82E0AA", "#F5B7B1"], legend=False, ax=axes[1, 0])
axes[1, 0].set_title("Максимальна ЧСС (thalach) залежно від діагнозу")
axes[1, 0].set_xticks([0, 1])
axes[1, 0].set_xticklabels(["Норма (0)", "Ризик ССЗ (1)"])
cp_plot = df.assign(cp=df["cp"].astype(int))
sns.countplot(data=cp_plot, x="cp", hue="target", palette=pal, ax=axes[1, 1])
axes[1, 1].set_title("Тип болю в грудях (cp) та наявність ССЗ")
fig.tight_layout()
save_fig(fig, "eda_distributions")

fig = plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5)
plt.title("Кореляційна матриця клінічних ознак UCI Heart Disease")
fig.tight_layout()
save_fig(fig, "correlation_matrix")

# ---------------------------------------------- 4. Поділ даних та моделі
X = df.drop(columns=["target"])
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"\nНавчальна вибірка: {len(X_train)} (хворих: {int(y_train.sum())});  "
      f"тестова: {len(X_test)} (хворих: {int(y_test.sum())})")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "SVM (RBF Kernel)": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, random_state=RANDOM_STATE),
}


def make_pipe(clf, scale=True):
    """Новий конвеєр із КЛОНОМ моделі: конвеєри не діляться станом."""
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", clone(clf)))
    return Pipeline(steps)


# --------------------------------------- 5. Таблиця 3.2: вплив масштабування
scaling_rows = []
for name, clf in models.items():
    p_ns = make_pipe(clf, scale=False).fit(X_train, y_train)
    p_sc = make_pipe(clf, scale=True).fit(X_train, y_train)
    assert p_ns[-1] is not p_sc[-1]
    pr_ns, pr_sc = p_ns.predict(X_test), p_sc.predict(X_test)
    scaling_rows.append({
        "Model": name,
        "Acc (без)": accuracy_score(y_test, pr_ns),
        "Recall (без)": recall_score(y_test, pr_ns),
        "AUC (без)": roc_auc_score(y_test, p_ns.predict_proba(X_test)[:, 1]),
        "Acc (з StandardScaler)": accuracy_score(y_test, pr_sc),
        "Recall (з StandardScaler)": recall_score(y_test, pr_sc),
        "AUC (з StandardScaler)": roc_auc_score(y_test, p_sc.predict_proba(X_test)[:, 1]),
    })
print("\n=== Вплив масштабування (тест, τ = 0,50) ===")
print(pd.DataFrame(scaling_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ----------------------- 6. Таблиця 3.3: порівняння моделей на тесті (τ = 0,50)
results = []
fig_cm, axes_cm = plt.subplots(1, 4, figsize=(15, 3.8))
fig_roc, ax_roc = plt.subplots(figsize=(7.5, 5.5))
for idx, (name, clf) in enumerate(models.items()):
    pipe = make_pipe(clf, scale=True).fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "AUC-ROC": roc_auc_score(y_test, y_proba),
        "FN": fn, "FP": fp,
    })
    ConfusionMatrixDisplay(cm, display_labels=["Норма", "ССЗ"]).plot(ax=axes_cm[idx], cmap="Blues", colorbar=False)
    axes_cm[idx].set_title(name, fontsize=9.5)
    axes_cm[idx].grid(False)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    ax_roc.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc_score(y_test, y_proba):.3f})")

fig_cm.tight_layout()
save_fig(fig_cm, "confusion_matrices")
ax_roc.plot([0, 1], [0, 1], "k--", lw=1)
ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
ax_roc.set_ylabel("True Positive Rate (Recall)")
ax_roc.set_title("Порівняння ROC-кривих моделей")
ax_roc.legend(loc="lower right")
fig_roc.tight_layout()
save_fig(fig_roc, "roc_curves")
print("\n=== Порівняльна оцінка моделей на тесті (τ = 0,50) ===")
print(pd.DataFrame(results).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ------------- 7. Таблиця 3.4: повторна стратифікована крос-валідація (5 x 5)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
scoring = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall",
           "F1": "f1", "AUC": "roc_auc"}
cv_rows = []
for name, clf in models.items():
    s = cross_validate(make_pipe(clf, scale=True), X_train, y_train, cv=cv, scoring=scoring)
    cv_rows.append({"Model": name,
                    **{k: f"{s['test_' + k].mean():.3f} ± {s['test_' + k].std():.3f}" for k in scoring}})
print("\n=== Крос-валідація 5x5 на навчальній вибірці (середнє ± SD) ===")
print(pd.DataFrame(cv_rows).to_string(index=False))

# --------- 8. Вибір порога на навчальній вибірці (out-of-fold) та перевірка на тесті
pipe_final = make_pipe(models[FINAL_MODEL], scale=True)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
p_oof = cross_val_predict(pipe_final, X_train, y_train, cv=skf, method="predict_proba")[:, 1]

th_rows = []
for th in np.round(np.arange(0.20, 0.601, 0.05), 2):
    yp = (p_oof >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_train, yp).ravel()
    th_rows.append({"Threshold": th, "Recall": tp / (tp + fn),
                    "Precision": tp / (tp + fp) if (tp + fp) else 0.0, "FN": fn, "FP": fp})
th_df = pd.DataFrame(th_rows)
print("\n=== OOF-оцінки на навчальній вибірці ===")
print(th_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

ok = th_df[th_df["Recall"] >= TARGET_RECALL]
TAU = float(ok["Threshold"].max()) if len(ok) else float(th_df.loc[th_df["Recall"].idxmax(), "Threshold"])
print(f"\nОбраний поріг τ = {TAU:.2f} (найвищий, за якого OOF-Recall >= {TARGET_RECALL})")

fig = plt.figure(figsize=(8, 4.5))
plt.plot(th_df["Threshold"], th_df["Precision"], lw=2, color="#2E86C1", marker="o", label="Precision (Точність)")
plt.plot(th_df["Threshold"], th_df["Recall"], lw=2, color="#CB4335", marker="o", label="Recall (Повнота)")
plt.axvline(TAU, color="#28B463", linestyle="--", lw=1.5, label=f"Обраний поріг ({TAU:.2f})")
plt.axvline(0.50, color="#7F8C8D", linestyle=":", lw=1.5, label="Стандартний поріг (0.50)")
plt.xlabel("Поріг класифікації")
plt.ylabel("Значення метрики (OOF, train)")
plt.title("Залежність Precision та Recall від порогу класифікації")
plt.legend(loc="upper right")
fig.tight_layout()
save_fig(fig, "threshold_curve")

pipe_final.fit(X_train, y_train)
p_test = pipe_final.predict_proba(X_test)[:, 1]
final_rows = []
for th in [0.50, TAU]:
    yp = (p_test >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, yp).ravel()
    final_rows.append({"Threshold": th,
                       "Accuracy": accuracy_score(y_test, yp),
                       "Precision": precision_score(y_test, yp, zero_division=0),
                       "Recall": recall_score(y_test, yp),
                       "F1-Score": f1_score(y_test, yp), "FN": fn, "FP": fp})
print("\n=== Одноразова перевірка на тестовій вибірці ===")
print(pd.DataFrame(final_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ---------------------------------------------- 9. Збереження моделі з порогом
joblib.dump({"pipeline": pipe_final, "threshold": TAU, "features": list(X.columns)}, MODEL_PATH)
print(f"\nМодель ({FINAL_MODEL}) збережено у {MODEL_PATH} (поріг τ = {TAU:.2f})")

# ------------------------- 10. Важливість ознак: w та відношення шансів exp(w)
coef = pd.Series(pipe_final.named_steps["model"].coef_[0], index=X.columns)
imp = pd.DataFrame({"w": coef, "exp(w)": np.exp(coef), "|w|": coef.abs()}).sort_values("|w|", ascending=False)
print("\n=== Стандартизовані коефіцієнти логістичної регресії ===")
print(imp.round(3).to_string())

order = imp.sort_values("|w|", ascending=True)
fig = plt.figure(figsize=(10, 6))
plt.barh(order.index, order["w"], color=["#CB4335" if w > 0 else "#2E86C1" for w in order["w"]])
plt.axvline(0, color="black", lw=0.8)
plt.title("Коефіцієнти логістичної регресії (стандартизовані ознаки)", fontsize=13)
plt.xlabel("w (червоний: збільшує ризик ССЗ, синій: зменшує)")
plt.ylabel("Ознака")
fig.tight_layout()
save_fig(fig, "feature_importance")