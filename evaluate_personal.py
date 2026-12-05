"""Evaluate the three fitted models on Group 3's personal memes."""
import argparse
import csv
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from predict import MODES, predict_multimodal

RATERS = tuple(f"rater{i}" for i in range(1, 6))
VOTES = {"funny": 1, "not funny": 0, "not_funny": 0}
BASELINE = "Always Funny baseline"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder with meta.csv and images/")
    parser.add_argument("--creator-intent", action="store_true", help="Use creator-intent labels")
    args = parser.parse_args()
    label_fields = ("creator_intent",) if args.creator_intent else RATERS
    with (args.folder / "meta.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"filename", "caption_text", *label_fields}
        if not required.issubset(reader.fieldnames or []):
            parser.error(f"meta.csv requires filename, caption_text and {', '.join(label_fields)}")
        rows = list(reader)
    if not rows:
        parser.error("meta.csv has no rows")

    actual, predictions, filenames = [], {mode: [] for mode in (*MODES, BASELINE)}, set()
    for row in rows:
        name = row["filename"].strip()
        caption = row["caption_text"].strip()
        if not name or name != Path(name).name or name in filenames or not caption:
            parser.error(f"Invalid or duplicate file name, or missing caption: {name!r}")
        filenames.add(name)
        try:
            votes = [VOTES[(row[field] or "").strip().lower()] for field in label_fields]
            label = int(sum(votes) > len(votes) / 2)
        except KeyError:
            parser.error(f"{name} needs Funny or Not Funny in {', '.join(label_fields)}")
        image = args.folder / "images" / name
        if not image.is_file():
            parser.error(f"Missing image: {image}")
        actual.append(label)
        row["label"] = label

    for row in rows:
        image = args.folder / "images" / row["filename"].strip()
        for mode in MODES:
            scores = predict_multimodal(image, row["caption_text"], mode)
            predictions[mode].append(int(scores["Funny"] > scores["Not Funny"]))
        predictions[BASELINE].append(1)

    output_prefix = "creator_intent" if args.creator_intent else "personal_test"
    metrics_path = args.folder / f"{output_prefix}_results.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Model", "Accuracy", "Macro F1", "Not Funny precision", "Not Funny recall"])
        for mode, predicted in predictions.items():
            writer.writerow([mode, round(accuracy_score(actual, predicted), 3),
                             round(f1_score(actual, predicted, average="macro", labels=[0, 1], zero_division=0), 3),
                             round(precision_score(actual, predicted, pos_label=0, zero_division=0), 3),
                             round(recall_score(actual, predicted, pos_label=0, zero_division=0), 3)])
    with (args.folder / f"{output_prefix}_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["filename", "caption_text", *label_fields, "label", *predictions])
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow({key: row[key] for key in ["filename", "caption_text", *label_fields, "label"]} |
                            {key: values[index] for key, values in predictions.items()})
    print(f"Scored {len(rows)} memes. Results saved to {metrics_path}.")


if __name__ == "__main__":
    main()

