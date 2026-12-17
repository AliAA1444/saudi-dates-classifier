"""Gradio demo: upload a photo of one date, get the top-3 varieties.

Run:  python app.py   (then open the local link it prints)
"""
from pathlib import Path

import gradio as gr

from src.predict import Predictor

predictor = Predictor()
EXAMPLES = sorted(str(p) for p in (Path(__file__).parent / "examples").glob("*.jpg"))

ABOUT = f"""
# Saudi dates classifier
Upload a photo of **one date fruit**. The app removes the background (rembg), crops to the fruit and
predicts the variety out of 13 Saudi varieties (SODA dataset).

**Read this before you trust it.** Each variety in the training data was photographed in one session,
with one phone, on one plain grey background. On photos of the same varieties taken in other setups
(other background, light or phone) accuracy drops a lot; see the README. Treat the result as a guess.
The app says "not sure" when the top probability is below {predictor.threshold:.0%}
(a level chosen with cross-validation on whole dates, never on test photos).
"""


def classify(image):
    if image is None:
        return None, None, "Upload a photo first."
    fruit, ranked, unsure = predictor(image)
    label = {name: p for name, p in ranked}
    if unsure:
        note = (f"⚠️ **Not sure.** The top probability is {ranked[0][1]:.0%}, below {predictor.threshold:.0%}. "
                "The answer may well be wrong.")
    else:
        note = f"Top guess: **{ranked[0][0]}** ({ranked[0][1]:.0%})."
    return fruit, label, note


with gr.Blocks(title="Saudi dates classifier") as demo:
    gr.Markdown(ABOUT)
    with gr.Row():
        with gr.Column():
            photo = gr.Image(type="pil", label="Photo of one date", height=360)
            button = gr.Button("Classify", variant="primary")
        with gr.Column():
            fruit = gr.Image(type="pil", label="Fruit after background removal", height=200)
            top3 = gr.Label(num_top_classes=3, label="Top 3 varieties")
            note = gr.Markdown()
    if EXAMPLES:
        gr.Examples(EXAMPLES, inputs=photo, label="Example photos from SODA (CC BY 4.0)")
    button.click(classify, inputs=photo, outputs=[fruit, top3, note])

if __name__ == "__main__":
    demo.launch()
