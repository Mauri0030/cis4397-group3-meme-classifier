# Is This Meme Actually Funny?

CIS 4397 • Group 3

David Urewuji, Ebubechukwu Nwachukwu, Jarett Redshaw, Mauricio Valbuena, and Shelby Cannon.

This project predicts **Funny** or **Not Funny** from a meme image and caption. The grading entry point is `predict_multimodal(image, caption)` in `predict.py`. The repository includes the fitted model bundle and the original Colab training notebook.

## Setup from a clean clone

Use Python 3.11. Clone the repository, open a terminal in its root, and run:

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in PowerShell. Then run:

```sh
python -m pip install -r requirements.txt
python app.py --smoke
python app.py
```

The first image prediction downloads the public ImageNet MobileNetV2 weights into the Keras cache and needs internet access. Subsequent runs reuse the cached weights. Launching the app prints the local URL. Upload a JPG or PNG, enter the caption, select a model, and submit. The image-only mode accepts an empty caption.

For a single command-line prediction:

```sh
python app.py --image path/to/meme.png --caption "Enter the meme caption here"
```

For Python callers:

```python
from predict import predict_multimodal

scores = predict_multimodal("path/to/meme.png", "Enter the meme caption here")
print(scores)
```

The GitHub Actions workflow runs the smoke check from a fresh checkout on Ubuntu. Successful inference returns one score per class. Scores close to 50/50 can occur and reflect the classifier's output.

## Training and evaluation

`Group3_Meme_Classifier_Final.ipynb` documents the run on Memotion 7K. Training requires the dataset's `labels.csv` and image ZIP. In Colab, point the notebook to those files and run the cells in order. The fitted bundle is included for inference, so grading does not require downloading the training dataset or retraining. Its scikit-learn serialization version is 1.6.1.

The matched Memotion holdout included 1,048 memes. Macro F1 was 0.520 for text only, 0.512 for image only, 0.522 for image + text, and 0.433 for the Always Funny baseline. The combined classifier's accuracy was 59.4%. Humor labels are subjective, and performance may change with new authors, topics, or meme formats.


## Evaluate the independently rated set

Put the final ratings CSV at `personal_test/meta.csv` and the images in `personal_test/images/`. The CSV needs `filename`, `caption_text`, and five independent votes per row, in `rater1` through `rater5`. Each vote is Funny or Not Funny.

```sh
python evaluate_personal.py personal_test
```

The evaluator derives the majority label, scores each model and the baseline, and writes the metrics and per-meme predictions to CSVs in that directory. The personal test set is submitted separately.
