"""Pelatihan dan evaluasi lokal untuk UCI SMS Spam Collection."""
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
MODEL = MODELS / "sms_spam_model.pkl"
METRICS = MODELS / "metrics.json"
LABELS = ["ham", "spam"]
ZIP_NAME = "sms+spam+collection.zip"
MEMBER = "SMSSpamCollection"


def find_source():
    for folder in [ROOT / "data", ROOT]:
        for name in [ZIP_NAME, MEMBER]:
            path = folder / name
            if path.is_file():
                return path
    for name in [ZIP_NAME, MEMBER]:
        for path in sorted((ROOT / "data").rglob(name)):
            if path.is_file():
                return path
    raise FileNotFoundError(f"Letakkan {ZIP_NAME} di folder {ROOT / 'data'}.")


def read_dataset(path):
    try:
        if path.suffix.lower() == ".zip":
            with ZipFile(path) as archive:
                members = [n for n in archive.namelist() if n.split("/")[-1] == MEMBER]
                if len(members) != 1:
                    raise ValueError(f"ZIP harus berisi tepat satu file {MEMBER}.")
                raw = archive.read(members[0])
        else:
            raw = path.read_bytes()
    except (BadZipFile, OSError, RuntimeError) as exc:
        raise ValueError(f"Gagal membaca {path.name}. Periksa akses dan kondisi file.") from exc
    try:
        content = raw.decode("utf-8-sig")
        encoding = "UTF-8"
    except UnicodeDecodeError:
        content = raw.decode("latin-1")
        encoding = "Latin-1"
    if not content.strip():
        raise ValueError("File dataset kosong.")
    if any(line.count("\t") > 1 for line in content.splitlines()):
        raise ValueError("Format tidak sesuai. Setiap baris harus berisi dua kolom TSV.")
    df = pd.read_csv(io.StringIO(content), sep="\t", header=None, names=["label", "message"],
                     quoting=csv.QUOTE_NONE, skip_blank_lines=False, keep_default_na=False, dtype=str)
    df["label"] = df["label"].str.strip().str.lower()
    df["message"] = df["message"].str.strip()
    missing = df.eq("")
    valid = df.loc[~missing.any(axis=1)]
    if not valid["label"].isin(LABELS).all():
        raise ValueError("Dataset memuat label selain ham atau spam.")
    duplicates = int(valid.duplicated().sum())
    clean = valid.drop_duplicates().reset_index(drop=True)
    if clean["message"].duplicated().any():
        raise ValueError("Satu pesan memiliki label berbeda. Periksa sumber dataset.")
    stats = dict(raw=len(df), clean=len(clean), encoding=encoding,
                 missing=missing.sum().to_dict(), missing_rows=int(missing.any(axis=1).sum()),
                 duplicates=duplicates, raw_counts=df.label.value_counts().to_dict(),
                 counts=clean.label.value_counts().reindex(LABELS, fill_value=0).to_dict())
    return clean, stats


def train():
    df, stats = read_dataset(find_source())
    print(json.dumps(stats, indent=2))
    if min(stats["counts"].values()) < 2:
        raise ValueError("Setiap kelas memerlukan minimal dua pesan untuk pembagian terstratifikasi.")
    x_train, x_test, y_train, y_test = train_test_split(
        df.message, df.label, test_size=0.2, random_state=42, stratify=df.label)
    pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("nb", MultinomialNB(alpha=0.1))])
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    report = classification_report(y_test, predictions, labels=LABELS, output_dict=True,
                                   zero_division=0)
    results = dict(dataset=stats, train_size=len(x_train), test_size=len(x_test), labels=LABELS,
                   accuracy=accuracy_score(y_test, predictions), precision=report["spam"]["precision"],
                   recall=report["spam"]["recall"], f1=report["spam"]["f1-score"],
                   classification_report=report,
                   confusion_matrix=confusion_matrix(y_test, predictions, labels=LABELS).tolist())
    MODELS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=MODELS) as folder:
        tmp_model, tmp_metrics = Path(folder) / MODEL.name, Path(folder) / METRICS.name
        joblib.dump(pipeline, tmp_model)
        tmp_metrics.write_text(json.dumps(results, indent=2), encoding="utf-8")
        tmp_model.replace(MODEL)
        tmp_metrics.replace(METRICS)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    try:
        train()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Pelatihan gagal. {error}") from error
