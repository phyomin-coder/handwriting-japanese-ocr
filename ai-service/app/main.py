import asyncio
import io
import logging
import os
import re
from contextlib import asynccontextmanager
from typing import Any, List, Tuple

import torch
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, Request, Depends
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, UnidentifiedImageError
# Make sure to import Qwen2_5_VLForConditionalGeneration and AutoProcessor
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# Configure logging at the top of the file to ensure all messages are captured
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

logger = logging.getLogger(__name__)

FORM_BBOX_RATIO = (0.01, 0.16, 0.69, 0.45)
FIELD_RATIOS = {
    "name_kanji": (0.18, 0.24, 0.58, 0.44),
    "kana": (0.18, 0.06, 0.58, 0.22),
    "gender": (0.66, 0.06, 0.95, 0.22),
    "birth_date": (0.66, 0.16, 0.95, 0.43),
    "postal_code": (0.18, 0.42, 0.35, 0.56),
    "address": (0.18, 0.54, 0.95, 0.92),
    "phone_number": (0.18, 0.74, 0.60, 0.97),
}

GENDER_BOXES = {
    "male": (0.66, 0.06, 0.70, 0.16),
    "female": (0.76, 0.06, 0.80, 0.16),
}

ERA_BOXES = {
    "meiji": (0.66, 0.14, 0.70, 0.23),
    "taisho": (0.73, 0.14, 0.77, 0.23),
    "showa": (0.80, 0.14, 0.84, 0.23),
    "heisei": (0.89, 0.14, 0.93, 0.23),
}

ERA_DISPLAY_NAMES = {
    "meiji": "明治",
    "taisho": "大正",
    "showa": "昭和",
    "heisei": "平成",
    "reiwa": "令和",
}

JAPANESE_CHAR_PATTERN = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
PUNCT_ONLY_PATTERN = re.compile(r"^[\s\W_\uFF0E\u3002\u30FB\u2026\u30FC\uFF0D\u2014\-]*$")


def load_ocr_engine(app: FastAPI) -> None:
    """Loads the Qwen2.5-VL-32B model and tokenizer."""
    try:
        # Changed the model id to the correct Qwen2.5-VL instruct model
        model_id = "Qwen/Qwen2.5-VL-32B-Instruct" 
        logger.info(f"Loading model: {model_id}...")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")

        # Correctly instantiating the Qwen2.5-VL model
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map="auto"
        )
        # Using AutoProcessor for VL models
        processor = AutoProcessor.from_pretrained(model_id)

        app.state.ocr_engine = (model, processor)
        app.state.ocr_engine_type = model_id
        app.state.engine_error = None

        logger.info(f"{model_id} loaded successfully.")

    except Exception as exc:
        logger.exception(f"Failed to load model {model_id}")
        app.state.ocr_engine = None
        app.state.ocr_engine_type = None
        app.state.engine_error = str(exc)


def get_ocr_engine(request: Request):

    engine = request.app.state.ocr_engine

    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="OCR engine is not ready"
        )

    return engine

def preprocess_image(image: Image.Image) -> Image.Image:
    """
    Applies basic preprocessing to a PIL image for better OCR.
    Returns a single enhanced PIL Image.
    """
    base = ImageOps.exif_transpose(image).convert("RGB")
    
    # Apply a combination of enhancements
    grayscale = ImageOps.grayscale(base)
    autocontrast = ImageOps.autocontrast(grayscale)
    sharpened = autocontrast.filter(ImageFilter.SHARPEN)
    return sharpened.convert("RGB")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\u3000", " ")).strip()


def score_text(text: str, hints: tuple[str, ...] = ()) -> int:
    normalized = normalize_text(text)
    if not normalized:
        return 0

    score = len(normalized)
    score += len(JAPANESE_CHAR_PATTERN.findall(normalized)) * 8

    if PUNCT_ONLY_PATTERN.match(normalized):
        score -= 100

    for hint in hints:
        if hint and hint in normalized:
            score += 30

    return score


def score_field_text(field_name: str, text: str) -> int:
    normalized = normalize_text(text)
    if not normalized:
        return -10**9

    if field_name == "kana":
        score = len(re.findall(r"[\u3040-\u30ff]", normalized)) * 12
        score += len(normalized)
        score -= len(re.findall(r"[\u4e00-\u9fff]", normalized)) * 4
        return score

    if field_name == "name_kanji":
        score = len(re.findall(r"[\u4e00-\u9fff]", normalized)) * 12
        score += normalized.count(" ") * 2
        score -= len(re.findall(r"[\u3040-\u30ff]", normalized)) * 3
        return score

    if field_name == "postal_code":
        score = len(re.findall(r"\d", normalized)) * 10
        if re.search(r"\d{3}[-－]\d{4}", normalized):
            score += 50
        return score

    if field_name == "phone_number":
        score = len(re.findall(r"\d", normalized)) * 8
        if re.search(r"0\d{1,4}[-－]\d{1,4}[-－]\d{3,4}", normalized):
            score += 50
        return score

    if field_name == "birth_date":
        score = len(re.findall(r"\d", normalized)) * 8
        if re.search(r"(明治|大正|昭和|平成|令和)", normalized):
            score += 40
        return score

    if field_name == "address":
        score = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff]", normalized)) * 6
        score += len(re.findall(r"\d", normalized)) * 4
        if "東京都" in normalized or "大阪府" in normalized or "北海道" in normalized:
            score += 25
        return score

    if field_name == "gender":
        if "female" in normalized or "女性" in normalized or "女" in normalized:
            return 100
        if "male" in normalized or "男性" in normalized or "男" in normalized:
            return 100
        return 0

    return score_text(normalized)


def crop_inner(image: Image.Image, box: tuple[float, float, float, float], inset: float = 0.02) -> Image.Image:
    width, height = image.size
    left = max(0, int(width * min(1.0, box[0] + inset)))
    top = max(0, int(height * min(1.0, box[1] + inset)))
    right = min(width, int(width * max(0.0, box[2] - inset)))
    bottom = min(height, int(height * max(0.0, box[3] - inset)))

    if right <= left or bottom <= top:
        return crop_ratio(image, box, padding=0.0)

    return image.crop((left, top, right, bottom))


def mean_darkness(image: Image.Image, threshold: int = 150) -> float:
    gray = ImageOps.grayscale(image)
    arr = np.array(gray)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr < threshold))


def detect_checked_box(image: Image.Image, boxes: dict[str, tuple[float, float, float, float]]) -> str | None:
    best_name = None
    best_score = 0.0

    for name, box in boxes.items():
        region = crop_inner(image, box, inset=0.01)
        score = mean_darkness(region, 140)
        if score > best_score:
            best_name = name
            best_score = score

    if best_score < 0.02:
        return None

    return best_name


def detect_gender_value(form: Image.Image) -> str | None:
    checked = detect_checked_box(form, GENDER_BOXES)
    if checked == "male":
        return "male"
    if checked == "female":
        return "female"
    return None


def detect_era_value(form: Image.Image) -> str | None:
    checked = detect_checked_box(form, ERA_BOXES)
    if checked is None:
        return None

    return ERA_DISPLAY_NAMES.get(checked)


def parse_birth_date_with_context(text: str | None, era_hint: str | None = None) -> tuple[str | None, str | None]:
    value = normalize_text(text or "")

    if era_hint is not None:
        era_hint = normalize_text(era_hint)
        if re.search(r"(\d{1,2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", value):
            match = re.search(r"(\d{1,2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", value)
            if match:
                year, month, day = map(int, match.groups())
                birth_date = f"{era_hint}{year}年{month}月{day}日"
                return birth_date, japanese_era_to_iso(era_hint, year, month, day)

        if re.search(r"(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{1,2})", value):
            match = re.search(r"(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{1,2})", value)
            if match:
                year, month, day = map(int, match.groups())
                birth_date = f"{era_hint}{year}年{month}月{day}日"
                return birth_date, japanese_era_to_iso(era_hint, year, month, day)

    birth_date, birth_date_iso = parse_birth_date(value)
    return birth_date, birth_date_iso


def ocr_image_with_local_engine(
    image: Image.Image,
    engine: Any
) -> str:
    """
    Performs OCR on an image using the loaded Qwen2.5-VL model.
    """
    try:
        model, processor = engine # Expect processor instead of tokenizer
        device = model.device

        prompt = "これは何の画像ですか？画像からすべての日本語テキストを書き写してください。"

        # Use the correct message format for Vision-Language models
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image}, 
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        # Apply processor formatting
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)

        model_inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(device)

        # Generate text
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=1024,
            do_sample=False
        )
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response = processor.batch_decode(
            generated_ids_trimmed, 
            skip_special_tokens=True, 
            clean_up_tokenization_spaces=False
        )[0]

        return normalize_text(response)
    except Exception as e:
        logger.exception(f"Qwen2.5-VL prediction error: {e}")
        return ""

def best_ocr_text(image: Image.Image, engine: Any, hints: tuple[str, ...] = ()) -> str:
    processed_image = preprocess_image(image)
    return ocr_image_with_local_engine(processed_image, engine)


def crop_ratio(image: Image.Image, box: tuple[float, float, float, float], padding: float = 0.01) -> Image.Image:
    width, height = image.size
    left = max(0, int(width * max(0.0, box[0] - padding)))
    top = max(0, int(height * max(0.0, box[1] - padding)))
    right = min(width, int(width * min(1.0, box[2] + padding)))
    bottom = min(height, int(height * min(1.0, box[3] + padding)))
    return image.crop((left, top, right, bottom))


def detect_form_bbox(image: Image.Image) -> tuple[int, int, int, int]:
    gray = ImageOps.grayscale(ImageOps.exif_transpose(image))
    width, height = gray.size
    pixels = gray.load()
    dark_threshold = 150

    row_counts = []
    for y in range(height):
        count = 0
        for x in range(width):
            if pixels[x, y] < dark_threshold:
                count += 1
        row_counts.append(count)

    row_trigger = max(int(width * 0.30), 80)
    candidate_rows = [idx for idx, count in enumerate(row_counts) if count >= row_trigger]
    if candidate_rows:
        top = candidate_rows[0]
        bottom = candidate_rows[-1]
    else:
        top = int(height * FORM_BBOX_RATIO[1])
        bottom = int(height * FORM_BBOX_RATIO[3])

    col_counts = []
    for x in range(width):
        count = 0
        for y in range(top, bottom + 1):
            if pixels[x, y] < dark_threshold:
                count += 1
        col_counts.append(count)

    col_trigger = max(int((bottom - top + 1) * 0.15), 50)
    candidate_cols = [idx for idx, count in enumerate(col_counts) if count >= col_trigger]
    if candidate_cols:
        left = candidate_cols[0]
        right = candidate_cols[-1]
    else:
        left = int(width * FORM_BBOX_RATIO[0])
        right = int(width * FORM_BBOX_RATIO[2])

    padding = 4
    return (
        max(0, left - padding),
        max(0, top - padding),
        min(width, right + padding),
        min(height, bottom + padding),
    )


def clean_name_kanji(text: str | None) -> str | None:
    value = normalize_text(text or "")
    value = re.sub(r"(?:氏名|姓名|漢字|またはアルファベット|フリガナ|フリカナ|ふりがな)[:：]?", "", value)
    value = re.sub(r"[^\u4e00-\u9fff々〆ヶ\s]", "", value)
    value = normalize_text(value)
    return value or None


def clean_kana(text: str | None) -> str | None:
    value = normalize_text(text or "")
    value = re.sub(r"(?:フリガナ|フリカナ|ふりがな|カナ|氏名|漢字|またはアルファベット)[:：]?", "", value)
    value = re.sub(r"[^\u3040-\u30ffー・\s]", "", value)
    value = normalize_text(value)
    return value or None


def normalize_gender(text: str | None) -> str | None:
    value = normalize_text(text or "")
    if "女性" in value or "女" in value:
        return "female"
    if "男性" in value or "男" in value:
        return "male"
    return None


def parse_birth_date(text: str | None) -> tuple[str | None, str | None]:
    value = normalize_text(text or "")

    era_match = re.search(r"(明治|大正|昭和|平成|令和)\s*(\d{1,2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", value)
    if era_match:
        era, year_str, month_str, day_str = era_match.groups()
        year = int(year_str)
        month = int(month_str)
        day = int(day_str)
        birth_date = f"{era}{year}年{month}月{day}日"
        return birth_date, japanese_era_to_iso(era, year, month, day)

    numeric_match = re.search(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", value)
    if numeric_match:
        year, month, day = map(int, numeric_match.groups())
        birth_date = f"{year:04d}年{month}月{day}日"
        return birth_date, f"{year:04d}-{month:02d}-{day:02d}"

    return None, None


def japanese_era_to_iso(era: str, year: int, month: int, day: int) -> str | None:
    base_years = {
        "明治": 1867,
        "大正": 1911,
        "昭和": 1925,
        "平成": 1988,
        "令和": 2018,
    }

    base_year = base_years.get(era)
    if base_year is None:
        return None

    return f"{base_year + year:04d}-{month:02d}-{day:02d}"


def normalize_postal_code(text: str | None) -> str | None:
    value = normalize_text(text or "")
    match = re.search(r"〒?\s*(\d{3})[-ー－]?\s*(\d{4})", value)
    if match:
        return f"{match.group(1)}-{match.group(2)}"

    match = re.search(r"〒?\s*(\d{7})", value)
    if match:
        digits = match.group(1)
        return f"{digits[:3]}-{digits[3:]}"

    return None


def normalize_phone_number(text: str | None) -> str | None:
    value = normalize_text(text or "").replace("ー", "-").replace("－", "-")
    match = re.search(r"0\d{1,4}-\d{1,4}-\d{3,4}", value)
    if match:
        return match.group(0)

    digits = re.sub(r"\D", "", value)
    if len(digits) == 10:
        return f"{digits[:2]}-{digits[2:6]}-{digits[6:]}"
    if len(digits) == 11:
        return f"{digits[:3]}-{digits[3:7]}-{digits[7:]}"

    return None


def normalize_address(text: str | None) -> str | None:
    value = normalize_text(text or "")
    value = re.sub(r"(?:住所|所在地)[:：]?", "", value)
    value = value.replace("\n", " ").replace("\r", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip() or None


def extract_field_text(
    form: Image.Image,
    box: tuple[float, float, float, float],
    engine: Any,
    hints: tuple[str, ...],
    field_name: str,
) -> str:
    regions = [
        crop_ratio(form, box, padding=0.00),
        crop_ratio(form, box, padding=0.01),
        crop_inner(form, box, inset=0.02),
    ]
    candidates: list[str] = []

    for region in regions:
        if region.width < 8 or region.height < 8:
            continue

        scaled_regions = [
            region,
            region.resize(
    (
        int(region.width * 2),
        int(region.height * 2)
    )
)
        ]
        for scaled in scaled_regions:
            text = ocr_image_with_local_engine(scaled, engine)
            candidates.append(text)

    return max(candidates, key=lambda text: score_field_text(field_name, text))


def has_meaningful_value(values: dict[str, Any]) -> bool:
    for key in ("name_kanji", "kana", "gender", "birth_date", "postal_code", "address", "phone_number"):
        if values.get(key):
            return True
    return False


def extract_structured_fields(image: Image.Image, engine: Any) -> dict[str, Any]:
    bbox = detect_form_bbox(image)
    form = image.crop(bbox).convert("RGB")

    full_text = best_ocr_text(form, engine, ("氏名", "フリガナ", "住所", "電話", "生年月日"))

    name_kanji_raw = extract_field_text(form, FIELD_RATIOS["name_kanji"], engine, ("氏名",), "name_kanji")
    kana_raw = extract_field_text(form, FIELD_RATIOS["kana"], engine, ("フリガナ", "カナ"), "kana")
    gender_raw = extract_field_text(form, FIELD_RATIOS["gender"], engine, ("男性", "女性"), "gender")
    birth_raw = extract_field_text(form, FIELD_RATIOS["birth_date"], engine, ("明治", "大正", "昭和", "平成", "令和"), "birth_date")
    postal_raw = extract_field_text(form, FIELD_RATIOS["postal_code"], engine, ("〒",), "postal_code")
    address_raw = extract_field_text(form, FIELD_RATIOS["address"], engine, ("住所",), "address")
    phone_raw = extract_field_text(form, FIELD_RATIOS["phone_number"], engine, ("電話",), "phone_number")

    gender_value = detect_gender_value(form) or normalize_gender(gender_raw) or normalize_gender(full_text)
    era_hint = detect_era_value(form)
    birth_date, birth_date_iso = parse_birth_date_with_context(birth_raw or full_text, era_hint)
    if birth_date is None:
        birth_date, birth_date_iso = parse_birth_date_with_context(full_text, era_hint)

    structured = {
        "name_kanji": clean_name_kanji(name_kanji_raw) or clean_name_kanji(full_text),
        "kana": clean_kana(kana_raw) or clean_kana(full_text),
        "gender": gender_value,
        "birth_date": birth_date,
        "birth_date_iso": birth_date_iso,
        "postal_code": normalize_postal_code(postal_raw) or normalize_postal_code(full_text),
        "address": normalize_address(address_raw) or normalize_address(full_text),
        "phone_number": normalize_phone_number(phone_raw) or normalize_phone_number(full_text),
        "raw_text": full_text,
        "bbox": bbox,
        "field_text": {
            "name_kanji": name_kanji_raw,
            "kana": kana_raw,
            "gender": gender_raw,
            "birth_date": birth_raw,
            "postal_code": postal_raw,
            "address": address_raw,
            "phone_number": phone_raw,
        },
    }

    return structured


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the OCR model during startup and attach it to the app state."""
    logger.info("Application starting up...")
    # Running in a separate thread to avoid blocking the event loop for a long time
    await asyncio.to_thread(
    load_ocr_engine,
    app
)
    yield

app = FastAPI(title="Japanese OCR Engine", lifespan=lifespan)

@app.get("/health")
async def health_check(request: Request):
    """
    Checks if the OCR engine is loaded and ready.
    """
    if request.app.state.ocr_engine is not None:
        return {"status": "ok", "model_loaded": True}

    if request.app.state.engine_error:
        raise HTTPException(
            status_code=503,
            detail=f"OCR engine failed to load: {request.app.state.engine_error}"
        )

    raise HTTPException(
        status_code=503,
        detail="OCR engine is loading."
    )


@app.post("/predict")
async def predict_image(file: UploadFile = File(...), engine: Any = Depends(get_ocr_engine)):
    """
    Receives an image, performs OCR, and returns structured data.
    """
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid image file provided.")

    structured_data = extract_structured_fields(image, engine)
    return {"success": True, "text": structured_data.get("raw_text"), "structured": structured_data}
