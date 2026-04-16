import argparse
import base64
import concurrent.futures
import json
import os
import time
import urllib.request
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


DEFAULT_MODEL = "nano-banana-2"
DEFAULT_SIZE = "1024x1024"
DEFAULT_RETRIES = 3
DEFAULT_DELAY = 0.8
DEFAULT_BASE_URL = "https://api.bltcy.ai/v1"

ROOT_DIR = Path(__file__).resolve().parent
CASES_DIR = ROOT_DIR / "cases"
CT_DICT_PATH = CASES_DIR / "ct_images_dict.json"
XRAY_DICT_PATH = CASES_DIR / "xray_images_dict.json"
CT_OUT_DIR = CASES_DIR / "ct_images"
XRAY_OUT_DIR = CASES_DIR / "x_ray_images"


def load_dict(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")
    return {str(k): str(v) for k, v in data.items()}


def normalize_base_url(raw_base: str) -> str:
    base = raw_base.strip().rstrip("/")
    if base.endswith("/images/generations"):
        base = base[: -len("/images/generations")]
    return base


def parse_api_keys(args_api_key: str | None, args_api_keys: str | None) -> list[str]:
    keys: list[str] = []
    candidates = [
        args_api_keys,
        os.getenv("OPENAI_API_KEYS"),
        os.getenv("BLTCY_API_KEYS"),
    ]
    for source in candidates:
        if source:
            parts = [p.strip() for p in source.split(",")]
            keys.extend([p for p in parts if p])
    if args_api_key:
        keys.insert(0, args_api_key.strip())
    else:
        single = os.getenv("OPENAI_API_KEY") or os.getenv("BLTCY_API_KEY")
        if single:
            keys.insert(0, single.strip())
    deduped: list[str] = []
    seen: set[str] = set()
    for k in keys:
        if k not in seen:
            seen.add(k)
            deduped.append(k)
    return deduped


def detect_image_ext(image_bytes: bytes) -> str:
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if image_bytes.startswith(b"RIFF") and b"WEBP" in image_bytes[:16]:
        return ".webp"
    if image_bytes.startswith(b"GIF8"):
        return ".gif"
    if image_bytes.startswith(b"BM"):
        return ".bmp"
    return ".bin"


def trim_to_image_start(image_bytes: bytes) -> bytes:
    signatures = [b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"RIFF", b"GIF8", b"BM"]
    for sig in signatures:
        idx = image_bytes.find(sig)
        if idx != -1:
            return image_bytes[idx:]
    return image_bytes


def decode_b64_payload(raw_b64: str) -> tuple[bytes, str | None]:
    payload = raw_b64.strip()
    mime: str | None = None

    if payload.startswith("data:image/") and "," in payload:
        header, payload = payload.split(",", 1)
        # e.g. data:image/jpeg;base64
        mime = header.split(";")[0].split(":", 1)[-1].strip().lower()

    try:
        image_bytes = base64.b64decode(payload, validate=True)
    except Exception:
        image_bytes = base64.b64decode(payload)

    image_bytes = trim_to_image_start(image_bytes)
    return image_bytes, mime


def build_prompt(description: str, modality: str) -> str:
    modality_block = (
        "Generate a realistic diagnostic grayscale CT image slice."
        if modality == "ct"
        else "Generate a realistic diagnostic grayscale X-ray radiograph."
    )
    return f"""You are generating synthetic medical imaging for algorithm testing.

{modality_block}

Strict requirements:
1. Reproduce the findings from this report description as faithfully as possible.
2. Prioritize abnormalities explicitly mentioned in the description.
3. If a structure/finding is not described, assume it is normal.
4. Preserve clinical left/right laterality exactly as the report intends.
   - Use patient-side anatomy orientation, even when it appears mirrored to viewers.
   - Example: a "left lung lesion" should be on the patient-left side.
5. Do not add labels, letters, numbers, rulers, arrows, watermarks, logos, or any text in the image.
6. Keep the image clean and radiology-like (single frame, no collage, no decorative effects).

Report description:
\"\"\"{description}\"\"\""""


def save_image_from_response(response, output_path: Path) -> None:
    if not response.data:
        raise ValueError("Empty image response data")
    item = response.data[0]

    if getattr(item, "b64_json", None):
        image_bytes, mime = decode_b64_payload(item.b64_json)
        ext = detect_image_ext(image_bytes)
        if ext == ".bin" and mime:
            if mime.endswith("png"):
                ext = ".png"
            elif mime.endswith("jpeg") or mime.endswith("jpg"):
                ext = ".jpg"
            elif mime.endswith("webp"):
                ext = ".webp"
        final_path = output_path.with_suffix(ext if ext != ".bin" else ".png")
        final_path.write_bytes(image_bytes)
        return final_path

    image_url = getattr(item, "url", None)
    if image_url:
        with urllib.request.urlopen(image_url, timeout=120) as r:
            image_bytes = r.read()
        image_bytes = trim_to_image_start(image_bytes)
        ext = detect_image_ext(image_bytes)
        final_path = output_path.with_suffix(ext if ext != ".bin" else ".png")
        final_path.write_bytes(image_bytes)
        return final_path

    raise ValueError("Unsupported image response format: missing b64_json/url")


def generate_one(
    client: OpenAI,
    key: str,
    desc: str,
    modality: str,
    out_dir: Path,
    model: str,
    size: str,
    retries: int,
    request_delay: float,
    overwrite: bool,
) -> None:
    existing_matches = list(out_dir.glob(f"{key}.*"))
    output_path = out_dir / f"{key}.png"
    if existing_matches and not overwrite:
        print(f"[skip] {key} exists")
        return
    if existing_matches and overwrite:
        for old in existing_matches:
            old.unlink(missing_ok=True)

    prompt = build_prompt(desc, modality)
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = client.images.generate(
                model=model,
                prompt=prompt,
                size=size,
                response_format="b64_json",
            )
            final_path = save_image_from_response(response, output_path)
            print(f"[ok]   {key} -> {final_path}")
            if request_delay > 0:
                time.sleep(request_delay)
            return
        except Exception as e:
            last_error = e
            print(f"[err]  {key} attempt {attempt}/{retries}: {e}")
            if attempt < retries:
                time.sleep(min(5.0 * attempt, 15.0))

    raise RuntimeError(f"Failed generating {key}: {last_error}") from last_error


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate CT and X-ray images from cases JSON dictionaries."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--size", default=DEFAULT_SIZE)
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_API_BASE", DEFAULT_BASE_URL),
        help="API base URL. Supports full endpoint URL too.",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("OPENAI_API_KEY", os.getenv("BLTCY_API_KEY")),
        help="API key (defaults to OPENAI_API_KEY or BLTCY_API_KEY).",
    )
    parser.add_argument(
        "--api-keys",
        default=os.getenv("OPENAI_API_KEYS", os.getenv("BLTCY_API_KEYS")),
        help="Comma-separated API keys for rotation and higher throughput.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel worker count (default: auto based on key count).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process first N images of each modality for quick runs.",
    )
    args = parser.parse_args()

    load_dotenv()
    api_keys = parse_api_keys(args.api_key, args.api_keys)
    if not api_keys:
        raise EnvironmentError(
            "Missing API key(s): set OPENAI_API_KEY/BLTCY_API_KEY or OPENAI_API_KEYS/BLTCY_API_KEYS"
        )

    api_base = normalize_base_url(args.base_url)
    clients = [OpenAI(api_key=k, base_url=api_base) for k in api_keys]

    ct_dict = load_dict(CT_DICT_PATH)
    xray_dict = load_dict(XRAY_DICT_PATH)

    if args.limit is not None and args.limit > 0:
        ct_items = list(ct_dict.items())[: args.limit]
        xray_items = list(xray_dict.items())[: args.limit]
    else:
        ct_items = list(ct_dict.items())
        xray_items = list(xray_dict.items())

    CT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    XRAY_OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Model: {args.model}")
    print(f"API keys: {len(api_keys)}")
    print(f"CT items: {len(ct_items)}")
    print(f"X-ray items: {len(xray_items)}")
    print(f"CT output dir: {CT_OUT_DIR}")
    print(f"X-ray output dir: {XRAY_OUT_DIR}")
    total_items = len(ct_items) + len(xray_items)
    default_workers = max(1, min(16, len(api_keys) * 4))
    workers = args.workers if args.workers and args.workers > 0 else default_workers
    workers = min(workers, total_items if total_items > 0 else 1)
    print(f"Workers: {workers}")

    failures: list[str] = []
    jobs = [(k, d, "ct", CT_OUT_DIR) for k, d in ct_items] + [
        (k, d, "xray", XRAY_OUT_DIR) for k, d in xray_items
    ]

    def run_job(index: int, job: tuple[str, str, str, Path]) -> tuple[str, str | None]:
        key, desc, modality, out_dir = job
        client = clients[index % len(clients)]
        try:
            generate_one(
                client=client,
                key=key,
                desc=desc,
                modality=modality,
                out_dir=out_dir,
                model=args.model,
                size=args.size,
                retries=args.retries,
                request_delay=args.delay,
                overwrite=args.overwrite,
            )
            return key, None
        except Exception as e:
            return key, str(e)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(run_job, idx, job): job[0] for idx, job in enumerate(jobs)
        }
        for future in concurrent.futures.as_completed(future_map):
            key = future_map[future]
            try:
                _, err = future.result()
                if err:
                    failures.append(f"{key}: {err}")
            except Exception as e:
                failures.append(f"{key}: {e}")

    if failures:
        print("\nFailed items:")
        for f in failures:
            print(f"- {f}")
        raise SystemExit(1)

    print("\nDone.")


if __name__ == "__main__":
    main()
