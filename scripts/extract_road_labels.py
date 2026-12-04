from pathlib import Path
from collections import Counter
import pandas as pd

CLASS_ID_TO_FEATURE = {
    "0": "speedbreakers_count",
    "1": "pithole_count",
    "2": "unpaved_count"
}

FEATURE_COLUMNS = [
    "pithole_count",
    "speedbreakers_count",
    "unpaved_count"
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def count_labels_in_file(label_path):

    counts = Counter()

    if not label_path.exists():
        return counts

    with label_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()

            if not line:
                continue

            class_id = line.split()[0]
            feature = CLASS_ID_TO_FEATURE.get(class_id)

            if feature is None:
                raise ValueError(f"Unknown class ID: {class_id}")

            counts[feature] += 1

    return counts


def build_labels_csv(input_dir, output_csv):

    rows = []

    image_paths = sorted(
        [
            path for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=lambda path: path.name.lower()
    )

    for image_path in image_paths:

        label_path = image_path.with_suffix(".txt")

        counts = count_labels_in_file(label_path)

        row = {
            "image_name": image_path.name,
            **{feature: counts[feature] for feature in FEATURE_COLUMNS}
        }

        rows.append(row)

    df = pd.DataFrame(rows)

    df.to_csv(output_csv, index=False)

    print(f"Generated {len(df)} rows")
    print(df[FEATURE_COLUMNS].sum())


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parent.parent

    input_dir = project_root / "data" / "IndianRoads"
    output_csv = project_root / "data" / "road_features.csv"

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    build_labels_csv(input_dir, output_csv)