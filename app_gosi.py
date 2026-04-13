"""
고시정보 추출기 웹앱 (FastAPI)

상세페이지 이미지를 업로드하면 고시정보 영역만 자동 추출합니다.
"""

import asyncio
import io
import json
import os
import shutil
import tempfile
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from extract_gosi import (
    scan_image_for_keywords,
    find_gosi_region,
    detect_yellow_pin,
)

app = FastAPI(title="고시정보 추출기")
app.mount("/static", StaticFiles(directory="static"), name="static")

BASE_DIR = Path(__file__).parent

# 설정
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
MAX_FILES_PER_BATCH = 10
JOB_TTL_SECONDS = 30 * 60  # 30분 후 정리
TEMP_DIR = Path(tempfile.gettempdir()) / "gosi_jobs"
TEMP_DIR.mkdir(exist_ok=True)

# 단일 스레드 (RAM 절약)
executor = ThreadPoolExecutor(max_workers=1)

# 잡 상태 저장 (인메모리)
jobs: dict[str, dict] = {}


def process_single_image(img_bytes: bytes, filename: str, output_dir: Path) -> dict:
    """단일 이미지에서 고시정보 추출. extract_gosi.py 로직 재사용."""
    img = Image.open(io.BytesIO(img_bytes))
    img_rgb = img.convert("RGB")

    scan_results = scan_image_for_keywords(img_rgb)

    if not scan_results:
        return {"filename": filename, "status": "error", "message": "고시정보를 찾지 못했습니다"}

    keywords = set()
    for r in scan_results:
        keywords.update(r.get("bracket_hits", []))

    region = find_gosi_region(scan_results, img, padding=20)
    if not region:
        return {"filename": filename, "status": "error", "message": "고시정보 영역을 특정할 수 없습니다"}

    y_start, y_end = region
    cropped = img_rgb.crop((0, y_start, img.width, y_end))

    # 결과 저장
    stem = Path(filename).stem
    out_filename = f"{stem}_gosi.png"
    out_path = output_dir / out_filename
    cropped.save(str(out_path), "PNG")

    return {
        "filename": filename,
        "status": "done",
        "result_filename": out_filename,
        "keywords": list(keywords),
        "region": {"y_start": y_start, "y_end": y_end, "height": y_end - y_start},
        "size": {"width": img.width, "height": y_end - y_start},
    }


async def process_batch(batch_id: str):
    """배치의 모든 이미지를 순차 처리."""
    job = jobs[batch_id]
    job_dir = TEMP_DIR / batch_id
    output_dir = job_dir / "results"
    output_dir.mkdir(exist_ok=True)

    loop = asyncio.get_event_loop()

    for i, file_info in enumerate(job["files"]):
        # 진행 상태 업데이트
        event = {
            "file": file_info["name"],
            "index": i,
            "total": len(job["files"]),
            "status": "processing",
        }
        await job["queue"].put(event)

        try:
            file_path = job_dir / "uploads" / file_info["name"]
            img_bytes = file_path.read_bytes()

            result = await loop.run_in_executor(
                executor, process_single_image, img_bytes, file_info["name"], output_dir
            )

            event = {**result, "file": file_info["name"], "index": i, "total": len(job["files"])}
            await job["queue"].put(event)
            job["results"].append(result)

        except Exception as e:
            event = {
                "file": file_info["name"],
                "index": i,
                "total": len(job["files"]),
                "status": "error",
                "message": str(e),
            }
            await job["queue"].put(event)

    # 완료 신호
    await job["queue"].put({"status": "complete"})
    job["done"] = True
    job["done_at"] = time.time()


@app.get("/")
async def index():
    html_path = BASE_DIR / "templates" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    if len(files) > MAX_FILES_PER_BATCH:
        raise HTTPException(400, f"최대 {MAX_FILES_PER_BATCH}개 파일까지 가능합니다")

    batch_id = uuid.uuid4().hex[:12]
    job_dir = TEMP_DIR / batch_id
    upload_dir = job_dir / "uploads"
    upload_dir.mkdir(parents=True)

    file_infos = []
    for f in files:
        if not f.content_type or not f.content_type.startswith("image/"):
            raise HTTPException(400, f"{f.filename}: 이미지 파일만 업로드 가능합니다")

        content = await f.read()
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(400, f"{f.filename}: 10MB 이하 파일만 가능합니다")

        save_path = upload_dir / f.filename
        save_path.write_bytes(content)
        file_infos.append({"name": f.filename, "size": len(content)})

    jobs[batch_id] = {
        "files": file_infos,
        "results": [],
        "queue": asyncio.Queue(),
        "done": False,
        "created_at": time.time(),
    }

    # 백그라운드 처리 시작
    asyncio.create_task(process_batch(batch_id))

    return {"batch_id": batch_id, "file_count": len(file_infos)}


@app.get("/progress/{batch_id}")
async def progress(batch_id: str):
    if batch_id not in jobs:
        raise HTTPException(404, "배치를 찾을 수 없습니다")

    async def event_stream():
        job = jobs[batch_id]
        while True:
            try:
                event = await asyncio.wait_for(job["queue"].get(), timeout=60)
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                if event.get("status") == "complete":
                    break
            except asyncio.TimeoutError:
                yield f"data: {json.dumps({'status': 'heartbeat'})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/result/{batch_id}/{filename}")
async def get_result(batch_id: str, filename: str):
    result_path = TEMP_DIR / batch_id / "results" / filename
    if not result_path.exists():
        raise HTTPException(404, "결과 파일을 찾을 수 없습니다")
    return FileResponse(result_path, media_type="image/png")


@app.get("/download-all/{batch_id}")
async def download_all(batch_id: str):
    if batch_id not in jobs:
        raise HTTPException(404, "배치를 찾을 수 없습니다")

    results_dir = TEMP_DIR / batch_id / "results"
    if not results_dir.exists():
        raise HTTPException(404, "결과가 없습니다")

    # ZIP 생성
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in results_dir.iterdir():
            if f.is_file():
                zf.write(f, f.name)

    zip_buffer.seek(0)

    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=gosi_results.zip"},
    )


@app.on_event("startup")
async def startup():
    """오래된 잡 정리 태스크."""
    async def cleanup_loop():
        while True:
            await asyncio.sleep(300)  # 5분마다
            now = time.time()
            expired = [
                bid for bid, job in jobs.items()
                if job.get("done") and now - job.get("done_at", now) > JOB_TTL_SECONDS
            ]
            for bid in expired:
                job_dir = TEMP_DIR / bid
                if job_dir.exists():
                    shutil.rmtree(job_dir, ignore_errors=True)
                jobs.pop(bid, None)

    asyncio.create_task(cleanup_loop())


@app.get("/health")
async def health():
    return {"status": "ok"}
