# Invoice OCR

Extract **vendor**, **date**, **total_price** from invoice images using PaddleOCR + Gemini LLM.

```
image → preprocessing → OCR (PaddleOCR) → extraction (Gemini) → JSON
```

---

## Setup

**Requirements:** Python 3.10+

```bash
pip install -r requirements.txt
```

**Environment — tạo file `.env`:**
```env
GEMINI_API_KEY=your_key_here
OCR_ENGINE=paddleocr
GEMINI_MODEL=gemini-2.0-flash
```

Lấy API key tại: https://aistudio.google.com/apikey

---

## Chạy

### 1 ảnh

```bash
# Trích xuất → in JSON ra console
python3 predict.py data/raw/batch1_1/batch1-0001.jpg

# Lưu JSON ra file
python3 predict.py data/raw/batch1_1/batch1-0001.jpg --output output/result.json

# Lưu ảnh debug OCR (bbox detection)
python3 predict.py data/raw/batch1_1/batch1-0001.jpg --save-debug output/debug.jpg

# Lưu ảnh so sánh 8 bước preprocessing + OCR detection
python3 predict.py data/raw/batch1_1/batch1-0001.jpg \
    --save-steps data/processed/batch1-0001/comparison.jpg
```

### Toàn bộ dataset (1,489 ảnh)

```bash
# Chạy tất cả
python3 batch_process.py

# Chạy 1 batch cụ thể
python3 batch_process.py --batch batch1_1

# Thử trước 10 ảnh
python3 batch_process.py --limit 10

# Tiếp tục nếu bị dừng giữa chừng
python3 batch_process.py --resume

# Kèm ảnh so sánh preprocessing cho mỗi ảnh
python3 batch_process.py --save-steps
```

---

## Kiểm tra kết quả

### Kết quả extraction

| File | Nội dung |
|---|---|
| `output/results.jsonl` | Mỗi dòng = 1 JSON `{file, batch, vendor, date, total_price}` |
| `output/evaluation.csv` | So sánh với ground truth, có cột `match` từng field |
| `output/errors.csv` | Ảnh bị lỗi kèm lý do |

### Ảnh preprocessing

| Path | Nội dung |
|---|---|
| `data/processed/<stem>/comparison.jpg` | Grid 8 bước: Original → Geometric → Grayscale → Shadow → Contrast → Denoise → Binary → OCR Detection |

**Liên kết giữa 2 output:** `evaluation.csv` cột `file` = `<stem>.jpg` → ảnh tương ứng tại `data/processed/<stem>/comparison.jpg`

Ví dụ: dòng `batch1-0001.jpg` trong CSV → xem `data/processed/batch1-0001/comparison.jpg`

### Accuracy report (in ra console sau khi chạy xong)

```
Evaluation: 1413/1489 images have ground truth
  vendor      :  xx.x%  (xxx/1413)
  date        :  xx.x%  (xxx/1413)
  total_price :  xx.x%  (xxx/1413)
```

---

## Chạy tests

```bash
pytest tests/test_preprocessing.py -v
```

---

## Cấu trúc thư mục

```
data/
  raw/batch1_{1,2,3}/        # 1,489 ảnh invoice gốc
  annotations/batch1_{1,2,3}.csv  # 1,413 ground truth records
  processed/<stem>/
    comparison.jpg           # ảnh so sánh 8 bước preprocessing

output/
  results.jsonl              # kết quả extraction (1 JSON/dòng)
  evaluation.csv             # so sánh với ground truth
  errors.csv                 # ảnh lỗi

src/
  preprocessing/
    geometric.py             # perspective, deskew, crop margin
    quality.py               # shadow removal, CLAHE, denoise, binarize
    layout.py                # connected components, line segmentation
  ocr/engine.py              # PaddleOCR wrapper
  extraction/llm_extractor.py # Gemini LLM extraction
  validation/output_validator.py # normalize date, amount, vendor
```
