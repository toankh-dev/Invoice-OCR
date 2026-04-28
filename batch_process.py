"""
Batch process all invoice images in data/raw/ using Gemini LLM extraction.
After processing, merges results with ground truth annotations and writes
output/evaluation.csv for direct accuracy comparison.

Usage:
    python3 batch_process.py                   # all batches
    python3 batch_process.py --batch batch1_1  # single batch
    python3 batch_process.py --resume          # skip already done
    python3 batch_process.py --limit 50        # process first N images
    python3 batch_process.py --save-steps      # save comparison grid per image
"""

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

RAW_DIR        = Path("data/raw")
ANNOTATION_DIR = Path("data/annotations")
OUTPUT_DIR     = Path("output")
RESULTS_FILE   = OUTPUT_DIR / "results.jsonl"
ERRORS_FILE    = OUTPUT_DIR / "errors.csv"
EVAL_FILE      = OUTPUT_DIR / "evaluation.csv"

EVAL_FIELDS = [
    "file", "batch",
    "vendor_pred",      "vendor_gt",      "vendor_match",
    "date_pred",        "date_gt",         "date_match",
    "total_price_pred", "total_price_gt",  "price_match",
    "has_annotation",
]

_DATE_FORMATS = [
    "%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d", "%Y/%m/%d",
    "%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y",
]
_STRIP_CURRENCY = re.compile(r"[\$€£]")


# ------------------------------------------------------------------ #
# Ground truth loader                                                  #
# ------------------------------------------------------------------ #

def load_ground_truth() -> dict:
    """Load all annotation CSVs → {filename: {vendor, date, total_price}}."""
    gt = {}
    for csv_path in sorted(ANNOTATION_DIR.glob("*.csv")):
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                filename = row["File Name"].strip()
                try:
                    data = json.loads(row["Json Data"])
                except json.JSONDecodeError:
                    continue
                invoice  = data.get("invoice", {})
                subtotal = data.get("subtotal", {})
                gt[filename] = {
                    "vendor": invoice.get("seller_name", ""),
                    "date":   _normalize_date(invoice.get("invoice_date", "")),
                    "total_price": _normalize_amount(subtotal.get("total", "")),
                }
    return gt


def _normalize_date(s: str) -> str:
    cleaned = re.sub(r"[.\-]", "/", s.strip())
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return s.strip()


def _normalize_amount(s: str) -> str:
    # Strip currency symbols, then collapse internal spaces (EU: "6 204,19")
    cleaned = _STRIP_CURRENCY.sub("", s.strip()).replace(" ", "")
    # EU format: comma is decimal separator, period/space were thousands
    # Matches: "6204,19"  "6.204,19"  "1.234,56"
    if re.match(r"^\d+(\.\d{3})*,\d{2}$", cleaned):
        cleaned = cleaned.replace(".", "").replace(",", ".")
    else:
        # US format: comma is thousands separator
        cleaned = cleaned.replace(",", "")
    try:
        return f"{float(cleaned):.2f}"
    except ValueError:
        return s.strip()


def _vendor_match(pred: str, gt: str) -> bool:
    """Case-insensitive, punctuation-stripped comparison."""
    def norm(s):
        return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
    return norm(pred) == norm(gt)


def _price_match(pred: str, gt: str) -> bool:
    try:
        return abs(float(pred) - float(gt)) < 0.02
    except ValueError:
        return False


# ------------------------------------------------------------------ #
# Image collection + resume                                            #
# ------------------------------------------------------------------ #

def collect_images(batch):
    dirs = [RAW_DIR / batch] if batch else sorted(RAW_DIR.iterdir())
    images = []
    for d in dirs:
        if d.is_dir():
            images.extend(sorted(d.glob("*.jpg")))
            images.extend(sorted(d.glob("*.png")))
    return images


def load_done(resume):
    if not resume or not RESULTS_FILE.exists():
        return set()
    done = set()
    with open(RESULTS_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["file"])
            except (json.JSONDecodeError, KeyError):
                pass
    return done


# ------------------------------------------------------------------ #
# Main batch runner                                                    #
# ------------------------------------------------------------------ #

def run_batch(batch, resume, limit):
    OUTPUT_DIR.mkdir(exist_ok=True)

    images  = collect_images(batch)
    if limit:
        images = images[:limit]

    done    = load_done(resume)
    pending = [img for img in images if img.name not in done]

    print(f"Total images : {len(images)}")
    print(f"Already done : {len(images) - len(pending)}")
    print(f"To process   : {len(pending)}")
    print(f"Comparison   : always → data/processed/<stem>/comparison.jpg")
    print()

    if not pending:
        print("Nothing to do. Delete output/results.jsonl or use --resume to reprocess.")
        _write_evaluation()
        return

    from predict import run_pipeline
    from src.ocr.engine import OCREngine

    print("Loading OCR model...", end=" ", flush=True)
    engine = OCREngine()
    engine.load()
    print("ready.\n")

    results_fh    = open(RESULTS_FILE, "a", encoding="utf-8")
    errors_fh     = open(ERRORS_FILE, "a", newline="", encoding="utf-8")
    errors_writer = csv.writer(errors_fh)
    if ERRORS_FILE.stat().st_size == 0:
        errors_writer.writerow(["file", "error"])

    ok_count = err_count = 0
    t_start  = time.time()

    for i, img_path in enumerate(pending, 1):
        elapsed = time.time() - t_start
        avg = elapsed / i if i > 1 else 0
        eta = avg * (len(pending) - i)
        pct = i / len(pending) * 100
        bar = "#" * int(30 * i / len(pending)) + "-" * (30 - int(30 * i / len(pending)))

        sys.stdout.write(
            f"\r[{bar}] {pct:5.1f}% {i}/{len(pending)}  "
            f"ok={ok_count} err={err_count}  ETA={eta:.0f}s  {img_path.name[:28]:<28}"
        )
        sys.stdout.flush()

        try:
            record = run_pipeline(str(img_path), engine=engine)
            record["file"]  = img_path.name
            record["batch"] = img_path.parent.name
            results_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            results_fh.flush()
            ok_count += 1
        except Exception as e:
            errors_writer.writerow([img_path.name, str(e)])
            errors_fh.flush()
            err_count += 1

    results_fh.close()
    errors_fh.close()

    elapsed = time.time() - t_start
    print(f"\n\nDone in {elapsed:.1f}s  ({elapsed/len(pending):.2f}s/image)")
    print(f"  Success : {ok_count}")
    print(f"  Errors  : {err_count}")
    if err_count:
        print(f"  Error log : {ERRORS_FILE}")

    _write_evaluation()


# ------------------------------------------------------------------ #
# Evaluation CSV                                                       #
# ------------------------------------------------------------------ #

def _write_evaluation():
    if not RESULTS_FILE.exists():
        return

    gt = load_ground_truth()

    results = []
    with open(RESULTS_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    if not results:
        return

    annotated = total = 0
    v_ok = d_ok = p_ok = 0

    with open(EVAL_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EVAL_FIELDS)
        writer.writeheader()

        for r in results:
            filename = r.get("file", "")
            g = gt.get(filename)
            has_gt = g is not None
            total += 1
            if has_gt:
                annotated += 1

            vendor_pred = r.get("vendor", "")
            date_pred   = r.get("date", "")
            price_pred  = r.get("total_price", "")

            vm = _vendor_match(vendor_pred, g["vendor"]) if has_gt else ""
            dm = (date_pred == g["date"])                 if has_gt else ""
            pm = _price_match(price_pred, g["total_price"]) if has_gt else ""

            if has_gt:
                v_ok += int(vm)
                d_ok += int(dm)
                p_ok += int(pm)

            writer.writerow({
                "file":             filename,
                "batch":            r.get("batch", ""),
                "vendor_pred":      vendor_pred,
                "vendor_gt":        g["vendor"]       if has_gt else "",
                "vendor_match":     vm,
                "date_pred":        date_pred,
                "date_gt":          g["date"]         if has_gt else "",
                "date_match":       dm,
                "total_price_pred": price_pred,
                "total_price_gt":   g["total_price"]  if has_gt else "",
                "price_match":      pm,
                "has_annotation":   has_gt,
            })

    n = annotated if annotated else 1
    print(f"\nEvaluation: {annotated}/{total} images have ground truth")
    print(f"  vendor      : {v_ok/n*100:5.1f}%  ({v_ok}/{annotated})")
    print(f"  date        : {d_ok/n*100:5.1f}%  ({d_ok}/{annotated})")
    print(f"  total_price : {p_ok/n*100:5.1f}%  ({p_ok}/{annotated})")
    print(f"\n  Evaluation CSV : {EVAL_FILE}")


# ------------------------------------------------------------------ #
# CLI                                                                  #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch process invoices + evaluate vs ground truth")
    parser.add_argument("--batch", default=None,
                        help="Single batch folder (e.g. batch1_1). Default: all batches.")
    parser.add_argument("--resume", action="store_true", default=False,
                        help="Skip images already in output/results.jsonl")
    parser.add_argument("--limit", type=int, default=None, metavar="N",
                        help="Process only the first N images")
    args = parser.parse_args()

    run_batch(
        batch=args.batch,
        resume=args.resume,
        limit=args.limit,
    )
