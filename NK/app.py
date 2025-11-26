import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from io import BytesIO
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet

import seaborn as sns


# -----------------------------
# Load Data
# -----------------------------
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target
labels = iris.target_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

clf = RandomForestClassifier()
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

report = classification_report(y_test, y_pred, target_names=labels)
conf_matrix = confusion_matrix(y_test, y_pred)
accuracy = clf.score(X_test, y_test)


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Iris Classifier", layout="wide")
st.title("🌼 Iris Flower Classification App")

st.subheader("Model Summary")
model_summary = f"""
Model: RandomForestClassifier  
Training samples: {len(X_train)}  
Testing samples: {len(X_test)}  
Accuracy: {accuracy:.2f}
"""
st.text(model_summary)

st.subheader("Classification Report")
st.text(report)


# Confusion matrix plot
fig_conf, ax_conf = plt.subplots()
sns.heatmap(conf_matrix, annot=True, cmap="Greens",
            xticklabels=labels, yticklabels=labels, ax=ax_conf)
st.pyplot(fig_conf)

# Feature importance plot
fig_feat, ax_feat = plt.subplots()
pd.Series(clf.feature_importances_, index=X.columns).sort_values().plot(
    kind='barh', ax=ax_feat)
st.pyplot(fig_feat)

# -----------------------------
# Sidebar Prediction
# -----------------------------
st.sidebar.header("Predict New Sample")

inputs = []
for i, col in enumerate(X.columns):
    value = st.sidebar.slider(
        f"{col}",
        float(X[col].min()), float(X[col].max()), float(X[col].mean())
    )
    inputs.append(value)

prediction = clf.predict([inputs])[0]
st.sidebar.success(f"Prediction: {labels[prediction]}")


# -----------------------------
# PDF Generator using Platypus
# -----------------------------
def generate_pdf(summary_text, report_text, fig1, fig2):

    buffer = BytesIO()
    pdf = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("<b>Model Summary</b>", styles["Heading2"]))
    elements.append(Paragraph(summary_text.replace("\n", "<br/>"), styles["Normal"]))
    elements.append(Spacer(1, 15))

    elements.append(Paragraph("<b>Classification Report</b>", styles["Heading2"]))
    elements.append(Paragraph(report_text.replace("\n", "<br/>"), styles["Code"]))
    elements.append(Spacer(1, 20))

    # Save plots to temp PNG
    img_buffer1 = BytesIO()
    fig1.savefig(img_buffer1, format="png", bbox_inches="tight")
    img_buffer1.seek(0)

    img_buffer2 = BytesIO()
    fig2.savefig(img_buffer2, format="png", bbox_inches="tight")
    img_buffer2.seek(0)

    elements.append(Paragraph("<b>Confusion Matrix</b>", styles["Heading2"]))
    elements.append(Image(img_buffer1, width=400, height=300))
    elements.append(Spacer(1, 20))

    elements.append(Paragraph("<b>Feature Importance</b>", styles["Heading2"]))
    elements.append(Image(img_buffer2, width=400, height=300))

    pdf.build(elements)
    buffer.seek(0)
    return buffer


# -----------------------------
# PDF Download Button
# -----------------------------
if st.button("Download Full PDF Report"):
    pdf_file = generate_pdf(model_summary, report, fig_conf, fig_feat)
    st.download_button(
        "📄 Download PDF Report",
        pdf_file,
        file_name="iris_report.pdf",
        mime="application/pdf",
    )
