# =====================================================
# STEP 1 : Import Libraries
# =====================================================

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier
)

from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import joblib
import seaborn as sns

# =====================================================
# STEP 2 : Model Dictionary
# =====================================================

models = {

    "Logistic Regression": LogisticRegression(),

    "KNN": KNeighborsClassifier(),

    "Decision Tree": DecisionTreeClassifier(),

    "Random Forest": RandomForestClassifier(),

    "SVM": SVC(),

    "Naive Bayes": GaussianNB(),

    "Gradient Boosting": GradientBoostingClassifier(),

    "AdaBoost": AdaBoostClassifier(),

    "Extra Trees": ExtraTreesClassifier(),

    "XGBoost": XGBClassifier()

}


# =====================================================
# STEP 3 : Train Model Function
# =====================================================

def train_model(
        model_name,
        X_train,
        X_test,
        y_train,
        y_test
):
    model = models[model_name]

    # Train Model

    model.fit(
        X_train,
        y_train
    )

    # Prediction

    predictions = model.predict(
        X_test
    )

    # Evaluation

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        predictions
    )

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    # =====================================================
    # Theme colours (match the Assay Bench front-end)
    # =====================================================

    INK = "#262F27"
    WAX = "#8B2E22"
    BRASS = "#A47C2B"
    PAPER = "#F4EEDD"
    LINE = "#C7BA98"

    plt.rcParams["font.family"] = "serif"

    # =====================================================
    # Confusion Matrix Graph — clearly labeled heatmap
    # =====================================================

    class_labels = sorted(set(list(y_test)) | set(list(predictions)))

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)

    cmap = sns.light_palette(WAX, as_cmap=True)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        cbar=True,
        square=True,
        linewidths=1.2,
        linecolor=PAPER,
        xticklabels=class_labels,
        yticklabels=class_labels,
        annot_kws={"size": 12, "weight": "bold", "color": INK},
        ax=ax
    )

    ax.set_title("Confusion Matrix", color=INK, fontsize=14, weight="bold", pad=14)
    ax.set_xlabel("Predicted label", color=INK, fontsize=11, labelpad=10)
    ax.set_ylabel("Actual label", color=INK, fontsize=11, labelpad=10)
    ax.tick_params(colors=INK, labelsize=10)

    fig.text(
        0.5, -0.02,
        "Each cell = how many test rows with that ACTUAL label were PREDICTED as the column label.\n"
        "The diagonal (top-left to bottom-right) is what the model got right.",
        ha="center", va="top", fontsize=8.5, color=INK, wrap=True
    )

    plt.tight_layout()
    plt.savefig("static/confusion_matrix.png", facecolor=PAPER, bbox_inches="tight", dpi=150)
    plt.close()

    # =====================================================
    # Metrics Bar Chart — accuracy / precision / recall / f1
    # =====================================================

    metric_names = ["Accuracy", "Precision", "Recall", "F1 Score"]
    metric_values = [accuracy * 100, precision * 100, recall * 100, f1 * 100]

    fig2, ax2 = plt.subplots(figsize=(5.6, 3.6))
    fig2.patch.set_facecolor(PAPER)
    ax2.set_facecolor(PAPER)

    bars = ax2.bar(
        metric_names,
        metric_values,
        color=BRASS,
        edgecolor=INK,
        linewidth=1,
        width=0.6
    )

    for bar, value in zip(bars, metric_values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{value:.1f}%",
            ha="center", va="bottom",
            color=INK, fontsize=10.5, weight="bold"
        )

    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Score (%)", color=INK, fontsize=11, labelpad=8)
    ax2.set_title("Model Metrics at a Glance", color=INK, fontsize=14, weight="bold", pad=14)
    ax2.tick_params(colors=INK, labelsize=10.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(LINE)
    ax2.spines["bottom"].set_color(LINE)
    ax2.yaxis.grid(True, color=LINE, linewidth=0.7, alpha=0.6)
    ax2.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig("static/metrics_chart.png", facecolor=PAPER, bbox_inches="tight", dpi=150)
    plt.close()

    # =====================================================
    # Save Model
    # =====================================================

    joblib.dump(
        model,
        "models/model.pkl"
    )

    return {

        "model": model,

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1": f1,

        "confusion_matrix": cm,

        "report": report

    }