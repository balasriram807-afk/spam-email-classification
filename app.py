import re, html, joblib, nltk
import gradio as gr
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

nltk.download("punkt_tab")
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))
model = joblib.load("optimized_svm_gridsearch.pkl")

RULES = {
    "asks for money": r"wire transfer|gift card|bank details|payment",
    "pushes urgency": r"urgent|as soon as possible|immediately|asap",
    "asks for login details": r"password|verify your account|log ?in",
}

def clean_text(text):
    text = html.unescape(text.lower())
    text = re.sub(r'\[[^\]]*\]\(mailto:[^)]+\)', ' EMAILTOKEN ', text)
    text = re.sub(r'mailto:', ' ', text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' URLTOKEN ', text)
    text = re.sub(r'\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b', ' EMAILTOKEN ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def explain(email):
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    tokens = [w for w in word_tokenize(clean_text(email)) if w not in stop_words]
    row = vectorizer.transform([" ".join(tokens)])
    words = vectorizer.get_feature_names_out()
    weights = classifier.coef_[0]
    parts = [(words[i], float(v * weights[i])) for i, v in zip(row.indices, row.data)]
    parts.sort(key=lambda p: abs(p[1]), reverse=True)
    return float(classifier.decision_function(row)[0]), parts

def highlight(email, effects):
    out = ""
    for piece in re.split(r"([A-Za-z0-9]+)", email):
        effect = effects.get(piece.lower())
        safe = html.escape(piece)
        if effect is None:
            out += safe
        else:
            color = "255,80,80" if effect > 0 else "60,190,100"
            strength = min(0.2 + abs(effect) * 2, 0.9)
            out += f'<span style="background:rgba({color},{strength:.2f})">{safe}</span>'
    return f'<div style="white-space:pre-wrap; line-height:1.8">{out}</div>'

def check(email):
    if not email.strip():
        return "Paste an email first", "", []
    score, parts = explain(email)
    label = "spam" if score > 0 else "ham"
    if abs(score) < 0.25:
        result = f"NOT SURE (leans {label}), score {score:+.2f}"
    else:
        result = f"{label.upper()}, score {score:+.2f}"
    found = [n for n, p in RULES.items() if re.search(p, email, re.IGNORECASE)]
    if found:
        result += "\nWarning signs: " + ", ".join(found)
    table = [[w, round(e, 2)] for w, e in parts[:8]]
    return result, highlight(email, dict(parts)), table

gr.Interface(
    fn=check,
    inputs=gr.Textbox(lines=8, label="Paste an email"),
    outputs=[gr.Textbox(label="Result"),
             gr.HTML(label="Highlighted email"),
             gr.Dataframe(headers=["word", "effect"], label="Why")],
    title="Spam Checker",
).launch()
