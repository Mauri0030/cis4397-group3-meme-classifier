# Is This Meme Actually Funny?

CIS 4397, Group 3  
David Urewuji, Ebubechukwu Nwachukwu, Jarett Redshaw, Mauricio Valbuena, and Shelby Cannon

We wanted to find out whether seeing a meme's image helps a model judge its humor. We tested three versions: caption only, image only, and both together. Each predicts **Funny** or **Not Funny**.

## Run the app

Clone this repo and open a terminal in the project folder. Use Python 3.11. Create a virtual environment with `python -m venv .venv`, then activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux.

```sh
python -m pip install -r requirements.txt
python app.py --smoke
python app.py
```

The last command prints a local address. Open it, upload a JPG or PNG, and enter the meme's caption. You can leave the caption blank in image-only mode. The first image prediction needs internet access to download the MobileNetV2 weights. Keras caches them for later runs.

The smoke test checks all three models. GitHub Actions runs it from a fresh Ubuntu checkout.

## Run a prediction from code

For grading, the entry point is `predict_multimodal(image, caption)` in `predict.py`.

```python
from predict import predict_multimodal

scores = predict_multimodal("path/to/meme.png", "Enter the meme caption here")
print(scores)
```

You can also run `python app.py --image path/to/meme.png --caption "Enter the meme caption here"`. Both methods return one score for each class.

## Training and results

The trained model file is included. To repeat training, open `Group3_Meme_Classifier_Final.ipynb` in Colab, point it to the Memotion 7K `labels.csv` and image ZIP, and run the cells in order. The model file was saved with scikit-learn 1.6.1.

On the 1,048-meme test split, macro F1 was 0.520 for caption only, 0.512 for image only, and 0.522 for both together. Always guessing Funny scored 0.433. The combined model got 59.4% accuracy.

## Run the personal test

Unzip the separately submitted test set into a folder with `meta.csv` and `images/`. If you name that folder `personal_test`, run:

```sh
python evaluate_personal.py personal_test --creator-intent
```

That matches the report's comparison against our intended humor labels. To score against independent ratings, fill all five columns (`rater1` through `rater5`) with Funny or Not Funny and run the same command without `--creator-intent`. The script saves the scores and the individual predictions as CSV files.
