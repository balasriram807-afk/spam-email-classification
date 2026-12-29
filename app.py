import re, html, joblib, nltk
import gradio as gr
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

nltk.download("punkt_tab")
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))
model = joblib.load("svm_fixed_tokens.pkl")

RULES = {
    "asks for money": r"wire transfer|gift card|bank details|payment",
    "pushes urgency": r"urgent|as soon as possible|immediately|asap",
    "asks for login details": r"password|verify your account|log ?in",
}

def clean_text(text):
    text = html.unescape(text.lower())
    text = re.sub(r'\[[^\]]*\]\(mailto:[^)]+\)', ' emailtoken ', text)
    text = re.sub(r'mailto:', ' ', text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' urltoken ', text)
    text = re.sub(r'\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b', ' emailtoken ', text)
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

REPO = "https://github.com/balasriram807-afk/spam-email-classification"

SPAM_EXAMPLE = ("prize-desk@secure-mail-alerts.co", "Urgent: verify your account within 24 hours",
    "Dear customer, your account will be suspended. Click http://bit.ly/x9 to verify your password and claim your free prize money now!!!")
SAFE_EXAMPLE = ("ravi@example.edu", "Project meeting on Monday",
    "Hi Susan, can we move the project meeting to Monday? I have attached the report. Thanks, Ravi")

def signals(text):
    found = [name.capitalize() for name, pattern in RULES.items() if re.search(pattern, text, re.IGNORECASE)]
    if re.search(r"https?://|www\.", text, re.IGNORECASE):
        found.append("Contains a link")
    if re.search(r"!{2,}", text):
        found.append("Excessive punctuation")
    return found

def panel(kind, title, note, score=None, chips=(), body=""):
    meter = ""
    if score is not None:
        width = max(2, min(98, 50 + score / 1.5 * 50))
        meter = f"""<div class="label">MODEL SCORE</div><div class="big">{score:+.2f}</div>
<div class="bar"><i class="{kind}" style="width:{width:.0f}%"></i><b></b></div>
<div class="ends"><span>Safe</span><span>0</span><span>Spam</span></div>"""
    chip_html = "".join(f'<span class="chip">{c}</span>' for c in chips) or '<span class="muted">None found</span>'
    extra = f'<div class="label">WHY (red = spam, green = safe)</div>{body}' if body else ""
    signal_block = f'<div class="label">WARNING SIGNS</div><div>{chip_html}</div>' if score is not None else ""
    return f"""<div class="verdict"><div class="label">VERDICT</div>
<span class="pill {kind}">{title}</span> <strong>{note}</strong>{meter}{signal_block}{extra}</div>"""

EMPTY = panel("unsure", "WAITING", "Paste an email or load an example")

def sender_mismatch(sender, text):
    if "@" not in sender:
        return False
    domain = sender.split("@")[-1].strip(" >").lower()
    for host in re.findall(r"https?://([^/\s:?#]+)", text, re.IGNORECASE):
        host = host.lower().rstrip(".")
        if not (host == domain or host.endswith("." + domain) or domain.endswith("." + host)):
            return True
    return False

def classify(sender, subject, body):
    text = f"{subject} {body}".strip()          # the model was trained on subject + body
    if not text:
        return EMPTY, []
    score, parts = explain(text)
    if abs(score) < 0.25:
        kind, title, note = "unsure", "NOT SURE", f"Leans {'spam' if score > 0 else 'safe'}. Check it yourself."
    elif score > 0:
        kind, title, note = "spam", "SPAM", "Looks like spam"
    else:
        kind, title, note = "safe", "SAFE", "Looks like a normal email"
    shown = highlight(f"{subject}\n\n{body}".strip(), dict(parts))
    chips = signals(f"{sender} {text}")
    if sender_mismatch(sender, text):
        chips.append("Link does not match sender")
        if kind == "safe":
            kind, title, note = "unsure", "CHECK", "Wording looks normal, but check the link."
    html_out = panel(kind, title, note, score, chips, shown)
    return html_out, [[w, round(e, 2)] for w, e in parts[:8]]

def card(title, text):
    return f'<div class="card"><h3>{title}</h3><p>{text}</p></div>'

def heading(kicker, title, sub=""):
    return f'<div class="kicker">{kicker}</div><h2>{title}</h2><p class="muted">{sub}</p>'

NAV = f"""<nav><span class="brand"><i></i>InboxShield</span>
<span class="links"><a href="#try">Try Classifier</a><a href="#how">How It Works</a><a href="#metrics">Model Metrics</a><a href="#faq">FAQ</a></span>
<a class="btn" href="#try">Scan an Email</a></nav>"""

HERO = f"""<header><div><span class="tag">NLP-powered spam detection</span>
<h1>Catch Spam Before<br>You Click It</h1>
<p>Paste an email and get a verdict in seconds, with a score and the words that drove it.</p>
<a class="btn" href="#try">Try Live Demo</a> <a class="btn light" href="{REPO}" target="_blank">View Source</a>
<p class="small">No sign-up needed.</p></div>
<div class="card sample"><span class="badge">Example</span><div class="label">ANALYZED EMAIL</div>
<p class="small">From: prize-desk@secure-mail-alerts.co</p><h3>Urgent: verify your account within 24 hours</h3>
<p>Your account will be suspended. Click the link to verify your password!!!</p>
<span class="chip">Pushes urgency</span><span class="chip">Asks for login details</span><span class="chip">Excessive punctuation</span></div></header>"""

HOW = '<section id="how">' + heading("HOW IT WORKS", "From raw email to clear verdict in three steps") + '<div class="grid">' + \
    card("1. Paste an email", "Add the subject and body from your mail client.") + \
    card("2. Clean and convert", "The text is cleaned and turned into TF-IDF numbers.") + \
    card("3. Verdict and reasons", "A linear SVM scores it, and each known word shows its effect.") + "</div></section>"

FEATURES = "<section>" + heading("KEY FEATURES", "Built for clarity, not black boxes") + '<div class="grid">' + \
    card("Explainable highlights", "Words are coloured by how they moved the score.") + \
    card("Honest uncertainty", "Scores close to zero are marked NOT SURE.") + \
    card("Warning signs", "Simple rules flag money requests, urgency, logins and links.") + "</div></section>"

def stat(name, value):
    return f'<div class="card"><p>{name}</p><div class="big blue">{value}</div></div>'

METRICS = '<section id="metrics">' + heading("MODEL METRICS", "Model performance snapshot",
    "Measured on 1,834 test emails from the SpamAssassin corpus. Precision, recall and F1 are for spam.") + \
    '<div class="grid four">' + stat("Accuracy", "99.35%") + stat("Precision", "98.74%") + stat("Recall", "98.74%") + stat("F1-Score", "98.74%") + \
    """</div><div class="card matrix"><div><h3>Safe vs. spam</h3><p>Green cells are correct calls.</p></div>
<div class="cells"><div class="ok"><b>1350</b>Safe, called safe</div><div class="no"><b>6</b>Safe, called spam</div>
<div class="no"><b>6</b>Spam, called safe</div><div class="ok"><b>472</b>Spam, called spam</div></div></div></section>"""

def faq(q, a):
    return f'<details class="card"><summary>{q}</summary><p>{a}</p></details>'

FAQ = '<section id="faq">' + heading("FAQ", "Questions, answered") + \
    faq("Is my email stored?", "The app code does not save what you paste. It is sent to a server to be scored, so avoid sensitive emails.") + \
    faq("What can I check?", "Pasted text. File uploads and attachments are not supported.") + \
    faq("Can it be wrong?", "Yes. It learned from old emails and can miss modern, targeted scams.") + \
    faq("Which model is it?", "TF-IDF features with a linear SVM.") + "</section>"

FOOTER = f'<footer><span class="brand"><i></i>InboxShield</span><a href="{REPO}" target="_blank">GitHub</a><p>Explainable spam detection. A student project.</p></footer>'

CSS = """
.gradio-container{max-width:1100px!important;margin:auto!important;background:#f8fafc!important;color:#0f172a}
html{scroll-behavior:smooth} footer:not(.gradio-container footer){}
h1,h2,h3{color:#0f172a!important;margin:6px 0!important} h1{font-size:48px!important;line-height:1.1!important} h2{font-size:32px!important}
p,summary,strong,.gradio-container .prose p{color:#475569} a{text-decoration:none!important}
nav{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px}
.brand{font-weight:800;font-size:20px;color:#0f172a;display:inline-flex;gap:8px;align-items:center}
.brand i{width:22px;height:22px;border-radius:6px;background:#2563eb;display:inline-block}
.links a{margin:0 12px;color:#334155!important}
.btn{display:inline-block;background:#2563eb;color:#fff!important;padding:10px 22px;border-radius:999px;font-weight:600}
.btn.light{background:#fff;color:#0f172a!important}
header{display:grid;grid-template-columns:1.2fr 1fr;gap:40px;align-items:center;padding:40px 0}
.tag,.kicker{color:#2563eb;font-weight:700;font-size:13px}.tag{background:#dbeafe;padding:6px 16px;border-radius:999px}
.card{background:#fff;border-radius:16px;padding:20px;box-shadow:0 1px 3px #0f172a14}
.sample{position:relative}.badge{position:absolute;right:-8px;top:-14px;background:#ef4444;color:#fff;padding:8px 18px;border-radius:999px;font-weight:700}
section{padding:36px 0;scroll-margin-top:10px}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.grid.four{grid-template-columns:repeat(4,1fr)}
.chip{display:inline-block;background:#fef3c7;color:#92400e;border-radius:999px;padding:5px 12px;margin:4px 6px 0 0;font-size:12px;font-weight:600}
.label{font-size:11px;font-weight:700;color:#64748b;margin:16px 0 6px}.small,.muted{font-size:13px;color:#64748b}
.verdict{background:#fff;border-radius:16px;padding:6px 20px 20px;color:#0f172a}
.verdict div{color:#0f172a}.verdict .label{color:#64748b}
.pill{display:inline-block;color:#fff;font-weight:700;padding:8px 22px;border-radius:999px;margin-right:8px}
.spam{background:#ef4444}.safe{background:#10b981}.unsure{background:#f59e0b}
.big{font-size:40px;font-weight:800;color:#0f172a}.blue{color:#2563eb}
.bar{position:relative;height:8px;background:#e2e8f0;border-radius:8px}.bar i{display:block;height:100%;border-radius:8px}
.bar b{position:absolute;left:50%;top:-3px;width:2px;height:14px;background:#64748b}
.ends{display:flex;justify-content:space-between;font-size:11px;color:#64748b}
.matrix{display:flex;justify-content:space-between;gap:20px;margin-top:16px;flex-wrap:wrap}
.cells{display:grid;grid-template-columns:1fr 1fr;gap:8px}.cells div{padding:10px 24px;border-radius:10px;text-align:center;font-size:12px;color:#0f172a}
.cells b{display:block;font-size:22px}.ok{background:#d1fae5}.no{background:#fee2e2}
details{margin-bottom:10px}summary{cursor:pointer;font-weight:700;color:#0f172a}
@media(max-width:800px){header,.grid,.grid.four{grid-template-columns:1fr}.links{display:none}h1{font-size:34px!important}}
"""

with gr.Blocks(title="InboxShield - Spam Checker") as demo:
    gr.HTML(NAV + HERO)
    with gr.Column(elem_id="try"):
        gr.HTML(heading("CLASSIFIER WORKSPACE", "Paste an email. See the verdict.", "Enter sender, subject and body, or load an example."))
        with gr.Row():
            with gr.Column():
                sender = gr.Textbox(label="Sender address", placeholder="e.g. support@paypa1-security.com")
                subject = gr.Textbox(label="Email subject")
                body = gr.Textbox(label="Email body", lines=7)
                with gr.Row():
                    spam_btn = gr.Button("Load spam example", size="sm")
                    safe_btn = gr.Button("Load safe example", size="sm")
                    clear_btn = gr.Button("Clear", size="sm")
                go = gr.Button("Classify Email", variant="primary")
            with gr.Column():
                result = gr.HTML(EMPTY)
                with gr.Accordion("Word scores", open=False):
                    table = gr.Dataframe(headers=["word", "effect"])
    gr.HTML(HOW + FEATURES + METRICS + FAQ + FOOTER)

    fields = [sender, subject, body]
    go.click(classify, inputs=fields, outputs=[result, table])
    spam_btn.click(lambda: SPAM_EXAMPLE, outputs=fields)
    safe_btn.click(lambda: SAFE_EXAMPLE, outputs=fields)
    clear_btn.click(lambda: ("", "", "", EMPTY, []), outputs=fields + [result, table])

demo.launch(css=CSS, theme=gr.themes.Soft(primary_hue="blue"),
            js="() => document.body.classList.remove('dark')")
