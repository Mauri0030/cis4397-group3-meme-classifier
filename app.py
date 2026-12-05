"""Local upload interface and command-line prediction."""
import argparse
import json
from pathlib import Path

from PIL import Image

from predict import MODES, predict_multimodal


def launch_app():
    import gradio as gr

    def classify(image, caption, mode):
        if image is None:
            raise gr.Error("Upload a meme image.")
        try:
            return predict_multimodal(image, caption, mode)
        except (ValueError, OSError) as error:
            raise gr.Error(str(error)) from error

    gr.Interface(
        fn=classify,
        inputs=[gr.Image(type="pil", label="Meme image"),
                gr.Textbox(label="Text written on the meme"),
                gr.Dropdown(list(MODES), value=MODES[0], label="Model")],
        outputs=gr.Label(label="Prediction"),
        title="Is This Meme Actually Funny?",
        description="CIS 4397 Group 3. Model scores estimate agreement with training labels.",
        flagging_mode="never",
    ).launch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--image", type=Path, help="Run a prediction on this image")
    inputs.add_argument("--smoke", action="store_true", help="Check all modes with a generated image")
    parser.add_argument("--caption", default="")
    parser.add_argument("--model", choices=MODES, default=MODES[0])
    args = parser.parse_args()

    if args.smoke:
        image = Image.new("RGB", (224, 224), (100, 120, 160))
        for mode in MODES:
            scores = predict_multimodal(image, "When the test finally passes", mode)
            if set(scores) != {"Funny", "Not Funny"} or not abs(sum(scores.values()) - 1) < 1e-6:
                raise RuntimeError(f"Unexpected prediction from {mode}: {scores}")
            print(mode, json.dumps(scores))
    elif args.image:
        print(json.dumps(predict_multimodal(args.image, args.caption, args.model), indent=2))
    else:
        launch_app()


if __name__ == "__main__":
    main()

