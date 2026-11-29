# app.py
# Gradio web app for the deepfake face detector (EfficientNetB3 trained on real/fake faces).
# Run: python app.py   then open http://127.0.0.1:7860

import csv
import os
from datetime import datetime

import gradio as gr
import numpy as np
from PIL import Image

IMG_SIZE = 224
MODEL_PATH = os.environ.get("MODEL_PATH", "deepfake_cnn.h5")
FEEDBACK_PATH = os.environ.get("FEEDBACK_PATH", "feedback.csv")
HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = [os.path.join(HERE, "examples", f) for f in
            ["realdetect1.png", "realdetect2.png", "fakedetect1.png", "fakedetect2.png"]]
MAX_HISTORY = 20
UNCERTAIN_BAND = 0.15  # within +/- this of the threshold, the result is shown as "Uncertain"

# ---- load model (optional: the UI still opens without one) ----
model = None
model_error = None
try:
    if os.path.exists(MODEL_PATH):
        from tensorflow.keras.models import load_model
        model = load_model(MODEL_PATH)
        print("Loaded model:", MODEL_PATH)
    else:
        model_error = f"No model file found at '{MODEL_PATH}'. Train one first (see README)."
except Exception as e:  # keep the UI running even if TensorFlow is missing or the file is bad
    model_error = f"Could not load model: {e}"
print(model_error or "Model ready.")


def preprocess(rgb):
    """Match the training pipeline: training used cv2.imread (BGR), so convert RGB -> BGR here."""
    import cv2
    from tensorflow.keras.applications.efficientnet import preprocess_input
    bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE)).astype("float32")
    return preprocess_input(bgr)


def predict_probs(rgb):
    """Return (p_real, p_fake) for one RGB numpy image."""
    if model is None:
        raise RuntimeError(model_error)
    x = preprocess(rgb)
    pred = model.predict(np.expand_dims(x, 0), verbose=0)[0]
    return float(pred[0]), float(pred[1])  # training labels: real=0, fake=1


def verdict(p_fake, threshold):
    if abs(p_fake - threshold) <= UNCERTAIN_BAND:
        return "Uncertain"
    return "Likely fake (AI-generated)" if p_fake > threshold else "Likely real"


def label_md(v, p_fake, threshold):
    return (f"### {v}\n"
            f"Chance AI-generated (model estimate): **{p_fake:.1%}**  \n"
            f"Decision threshold: {threshold:.2f} | Uncertain band: ±{UNCERTAIN_BAND:.2f}")


# ---- handlers ----
def check_single(img, threshold, history, last):
    if img is None:
        return None, "Upload an image first.", history, history, last
    if model is None:
        return None, f"⚠️ {model_error}", history, history, last
    p_real, p_fake = predict_probs(img)
    v = verdict(p_fake, threshold)
    entry = [datetime.now().strftime("%H:%M:%S"), v, round(p_fake * 100, 1)]
    history = ([entry] + history)[:MAX_HISTORY]
    last = {"verdict": v, "p_fake": p_fake}
    return ({"Real": p_real, "Fake": p_fake}, label_md(v, p_fake, threshold),
            history, history, last)


def check_batch(files, threshold):
    if not files:
        return [], "Add one or more images."
    if model is None:
        return [], f"⚠️ {model_error}"
    rows = []
    for f in files:
        path = getattr(f, "name", f)
        name = os.path.basename(path)
        try:
            img = np.array(Image.open(path).convert("RGB"))
            _, p_fake = predict_probs(img)
            rows.append([name, verdict(p_fake, threshold), round(p_fake * 100, 1)])
        except Exception as e:
            rows.append([name, "Error (not a readable image)", None])
    counts = {}
    for r in rows:
        counts[r[1]] = counts.get(r[1], 0) + 1
    summary = " | ".join(f"{k}: {v}" for k, v in counts.items())
    return rows, f"Checked {len(rows)} image(s). {summary}"


def save_feedback(actual, last):
    if not last:
        return "Check an image first, then give feedback."
    if actual is None:
        return "Choose what the image really is."
    new_file = not os.path.exists(FEEDBACK_PATH)
    try:
        with open(FEEDBACK_PATH, "a", newline="") as fh:
            w = csv.writer(fh)
            if new_file:
                w.writerow(["time", "model_verdict", "p_fake", "actual"])
            w.writerow([datetime.now().isoformat(timespec="seconds"),
                        last["verdict"], round(last["p_fake"], 4), actual])
        return f"Saved. Thanks, this helps track accuracy (file: {FEEDBACK_PATH})."
    except OSError as e:
        return f"Could not save feedback: {e}"


def clear_history():
    return [], []


# ---- layout ----
CSS = """
.verdict-box {min-height: 120px}
footer {display: none !important}
"""

with gr.Blocks(title="Deepfake Image Checker") as demo:
    gr.Markdown("# 🔍 Deepfake Image Checker\n"
                "Upload a face photo to estimate whether it is real or AI-generated. "
                "Results are estimates, not proof.")
    if model is None:
        gr.Markdown(f"> ⚠️ **No model loaded.** {model_error}")

    threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.01,
                          label="Decision threshold (higher = fewer 'fake' calls)")
    last_result = gr.State(None)
    history_state = gr.State([])

    with gr.Tab("Single image"):
        with gr.Row():
            with gr.Column(scale=1):
                img_in = gr.Image(type="numpy", label="Image", sources=["upload", "clipboard"], height=320)
                check_btn = gr.Button("Check image", variant="primary")
                gr.Examples(examples=EXAMPLES, inputs=img_in, label="Try a sample",
                            examples_per_page=4, cache_examples=False)
            with gr.Column(scale=1):
                verdict_md = gr.Markdown("Upload an image and press **Check image**.", elem_classes=["verdict-box"])
                probs = gr.Label(num_top_classes=2, label="Probabilities")
                gr.Markdown("**Was this right?** Tell the app what the image really is:")
                with gr.Row():
                    actual = gr.Radio(["Real", "Fake"], label="Actual", value=None)
                    fb_btn = gr.Button("Save feedback")
                fb_msg = gr.Markdown()

    with gr.Tab("Batch"):
        gr.Markdown("Upload several images at once. Each one gets a verdict in the table.")
        files_in = gr.File(file_count="multiple", file_types=["image"], label="Images")
        batch_btn = gr.Button("Check all", variant="primary")
        batch_status = gr.Markdown()
        batch_table = gr.Dataframe(headers=["File", "Verdict", "AI %"], interactive=False, wrap=True)

    with gr.Tab("History"):
        gr.Markdown(f"The last {MAX_HISTORY} single-image checks in this session.")
        hist_table = gr.Dataframe(headers=["Time", "Verdict", "AI %"], interactive=False, wrap=True)
        clear_btn = gr.Button("Clear history")

    with gr.Tab("About"):
        gr.Markdown(
            "**How it works.** An EfficientNetB3 network (pretrained on ImageNet) is fine-tuned on a "
            "dataset of real and AI-generated faces. It outputs a probability for each class.\n\n"
            "**Limits.** It was trained on faces from one dataset. Expect weaker results on other "
            "generators, non-face images, heavy compression or screenshots. A confident wrong answer "
            "is possible. Don't use this alone to accuse anyone.\n\n"
            "**Credits.** Original project by lazycustard (GPL-3.0). This version adds the batch and "
            "history tabs, adjustable threshold, feedback logging, and an RGB/BGR fix."
        )

    check_btn.click(check_single, [img_in, threshold, history_state, last_result],
                    [probs, verdict_md, hist_table, history_state, last_result])
    img_in.change(lambda: (None, "Upload an image and press **Check image**."), None, [probs, verdict_md])
    batch_btn.click(check_batch, [files_in, threshold], [batch_table, batch_status])
    fb_btn.click(save_feedback, [actual, last_result], [fb_msg])
    clear_btn.click(clear_history, None, [hist_table, history_state])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)), css=CSS)
