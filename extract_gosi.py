"""
상세페이지 고시정보 자동 추출기

긴 상세페이지 이미지에서 고시정보([제품명], [식품유형], [원산지] 등) 영역만
자동 감지하여 크롭 저장합니다.

사용법:
    # 단일 이미지
    python extract_gosi.py 상세페이지.png

    # 여러 이미지 한번에
    python extract_gosi.py *.png

    # 출력 폴더 지정
    python extract_gosi.py 상세페이지.png --output-dir ./고시정보

    # 미리보기 (감지 영역 표시만)
    python extract_gosi.py 상세페이지.png --preview

    # 감지 범위 상하 패딩 조절
    python extract_gosi.py 상세페이지.png --padding 30
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pytesseract
from PIL import Image, ImageDraw


# 고시정보 대괄호 패턴에 쓰이는 키워드 (가장 확실한 시그널)
BRACKET_KEYWORDS = [
    "제품명", "식품유형", "원산지", "원재료명", "제조사",
    "수입업체", "수입원", "알콜분", "알코올분", "제조번호",
    "보관방법", "반품", "교환", "원료명", "함량",
    "알코올", "제조원", "판매원", "유통기한", "내용량",
    "용량", "알콜분및용량", "알코올분및용량",
]

# 고시정보 끝 이후 나오는 키워드 (여기부터 잘라냄)
# 19세 판매금지, 경고문은 고시정보에 포함 → 예약픽업 면책만 END 처리
END_KEYWORDS = [
    "예약픽업", "불이익", "책임지지",
    "이마트24가", "이마트24",
]

SCAN_STRIP_HEIGHT = 80  # OCR 스캔 단위 높이 (px)
BOTTOM_RATIO = 0.45  # 하단 45%만 스캔 (고시정보는 항상 하단)


def scan_image_for_keywords(
    img: Image.Image,
    strip_height: int = SCAN_STRIP_HEIGHT,
    bottom_ratio: float = BOTTOM_RATIO,
) -> list[dict]:
    """이미지 하단을 스트립 단위로 OCR 스캔, 대괄호 패턴 우선 감지."""
    width, height = img.size
    scan_start = int(height * (1 - bottom_ratio))
    results = []

    step = strip_height // 2
    for y in range(scan_start, height - strip_height + 1, step):
        strip = img.crop((0, y, width, min(y + strip_height, height)))
        try:
            text = pytesseract.image_to_string(strip, lang="kor+eng", config="--psm 6")
        except Exception:
            text = ""

        text_clean = text.replace(" ", "").replace("\n", "")

        # 대괄호 패턴 [키워드] 감지 (가장 신뢰도 높음)
        bracket_hits = []
        for kw in BRACKET_KEYWORDS:
            if f"[{kw}]" in text_clean or f"〔{kw}〕" in text_clean:
                bracket_hits.append(kw)
            # OCR이 대괄호를 못 읽는 경우: (키워드) 또는 |키워드| 패턴도 허용
            elif f"({kw})" in text_clean or f"|{kw}|" in text_clean:
                bracket_hits.append(kw)

        end_hits = [kw for kw in END_KEYWORDS if kw in text_clean]

        if bracket_hits or end_hits:
            results.append({
                "y": y,
                "y_end": min(y + strip_height, height),
                "text": text_clean[:100],
                "bracket_hits": bracket_hits,
                "end_hits": end_hits,
            })

    return results


def detect_yellow_pin(img: Image.Image, y_from: int) -> int | None:
    """y_from 이후 영역에서 노란 핀 아이콘의 y좌표를 색상으로 감지.

    핀 아이콘 특성:
    - 금색/노란색, 밝은 배경(흰색/연회색) 위에 놓임
    - 작은 면적 (가로 <60px, 세로 <60px)
    - 이미지 좌측 1/3 이내에 위치
    - 주변이 밝은 색 (고시정보의 어두운 배경 위 금색과 구별)
    """
    arr = np.array(img.convert("RGB"))[y_from:]
    if arr.size == 0:
        return None

    h, w = arr.shape[:2]
    left_third = w // 3  # 좌측 1/3 영역만 탐색

    arr_left = arr[:, :left_third, :]
    r, g, b = arr_left[:, :, 0], arr_left[:, :, 1], arr_left[:, :, 2]

    # 금색/노란색 픽셀 마스크
    gold_mask = (
        (r > 200) & (r < 250) &
        (g > 170) & (g < 230) &
        (b > 30) & (b < 120) &
        (r > b + 80)  # 더 엄격: 빨강이 파랑보다 80 이상 강해야
    )

    gold_per_row = gold_mask.sum(axis=1)

    # 연속된 금색 행 블록 찾기
    y_rel = 0
    while y_rel < h:
        if gold_per_row[y_rel] > 3:
            block_start = y_rel
            max_width = 0
            while y_rel < h and gold_per_row[y_rel] > 0:
                max_width = max(max_width, int(gold_per_row[y_rel]))
                y_rel += 1
            block_height = y_rel - block_start

            # 핀 = 아주 작은 덩어리 (가로 <60px, 세로 <60px)
            if max_width < 60 and block_height < 60:
                # 주변 배경이 밝은지 확인 (핀은 밝은 면책 영역 위에 있음)
                ctx_y = max(0, block_start - 5)
                ctx_region = arr[ctx_y:ctx_y + 10, :, :]
                bg_brightness = ctx_region.mean()
                if bg_brightness > 180:  # 밝은 배경 위의 핀만 인정
                    return y_from + block_start
        else:
            y_rel += 1

    return None


def _find_content_end(img: Image.Image, y_after_gosi: int, padding: int) -> int:
    """마지막 고시 키워드 이후 경고문까지 포함하고, 그 뒤 빈 공간에서 자르기.

    경고문 + 19세 배지는 보통 고시 키워드 이후 200~400px 범위에 있음.
    그 뒤에 밝은 배경의 빈 줄이 연속되면 거기서 자름.
    """
    arr = np.array(img.convert("RGB"))
    h = arr.shape[0]

    # 고시 키워드 이후 최대 500px 범위에서 탐색
    search_end = min(h, y_after_gosi + 500)

    # 각 행의 밝기 (평균)
    row_brightness = arr[y_after_gosi:search_end].mean(axis=(1, 2))

    # 밝은 빈 줄 (밝기 > 240) 이 연속 20줄 이상 → 섹션 경계
    consecutive_blank = 0
    for i, brightness in enumerate(row_brightness):
        if brightness > 235:
            consecutive_blank += 1
            if consecutive_blank >= 20:
                # 빈 줄 시작 지점에서 자름
                return y_after_gosi + i - consecutive_blank
        else:
            consecutive_blank = 0

    # 빈 줄 못 찾으면 기본 패딩
    return y_after_gosi + padding


def find_gosi_region(
    scan_results: list[dict],
    img: Image.Image,
    padding: int = 20,
) -> tuple[int, int] | None:
    """스캔 결과에서 고시정보 시작~끝 y좌표를 결정."""
    img_height = img.height

    # 대괄호 키워드가 감지된 스트립들
    gosi_strips = [r for r in scan_results if r["bracket_hits"]]
    if not gosi_strips:
        return None

    # 고시정보 시작: 대괄호 키워드가 처음 나타나는 위치
    y_start = gosi_strips[0]["y"]

    # 고시정보 끝 결정 (우선순위):
    # 1) 노란 핀 아이콘 감지 → 핀 직전에서 자름
    # 2) END 키워드 감지 → 키워드 직전에서 자름
    # 3) 둘 다 없으면 마지막 고시 키워드 위치 사용

    # 경고문 이후 영역에서 노란 핀 탐색
    last_gosi_y = gosi_strips[-1]["y_end"]
    pin_y = detect_yellow_pin(img, last_gosi_y)

    end_strips = [r for r in scan_results if r["end_hits"] and r["y"] > y_start]

    if pin_y is not None:
        # 노란 핀 직전에서 넉넉히 자름
        y_end = pin_y - padding * 2
    elif end_strips:
        # END 키워드(예약픽업 등) 위의 핀/여백까지 충분히 잘라냄
        y_end = end_strips[0]["y"] - padding * 4
    else:
        # 마지막 고시 키워드 이후, 경고문 포함 영역에서
        # 배경색 빈 줄이 넓게(>30px) 나타나는 지점을 끝으로 설정
        y_end = _find_content_end(img, gosi_strips[-1]["y_end"], padding)

    # 시작점 패딩
    y_start = max(0, y_start - padding)
    y_end = min(img_height, y_end)

    # 최소 높이 체크
    if y_end - y_start < 100:
        return None

    return (y_start, y_end)


def preview_region(
    img: Image.Image,
    region: tuple[int, int],
    output_path: str,
):
    """감지된 고시정보 영역을 표시한 미리보기 생성."""
    preview = img.copy()
    draw = ImageDraw.Draw(preview)
    w = img.width
    y_start, y_end = region

    # 고시정보 영역 외부를 반투명하게
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    overlay_draw.rectangle([0, 0, w, y_start], fill=(0, 0, 0, 120))
    overlay_draw.rectangle([0, y_end, w, img.height], fill=(0, 0, 0, 120))

    if preview.mode != "RGBA":
        preview = preview.convert("RGBA")
    preview = Image.alpha_composite(preview, overlay)

    # 테두리
    draw = ImageDraw.Draw(preview)
    draw.rectangle([0, y_start, w - 1, y_end], outline=(0, 200, 0), width=3)
    draw.text((10, y_start + 5), "GOSI INFO", fill=(0, 200, 0))

    preview.save(output_path)
    print(f"  미리보기: {output_path}")


def process_image(
    img_path: Path,
    output_dir: str,
    fmt: str,
    padding: int,
    preview: bool,
):
    """단일 이미지 처리."""
    print(f"\n{'='*50}")
    print(f"처리 중: {img_path.name}")

    img = Image.open(img_path)
    print(f"  크기: {img.width}x{img.height}px")

    # RGB 변환 (RGBA 등 대응)
    img_rgb = img.convert("RGB")

    # OCR 스캔
    print("  OCR 스캔 중...")
    scan_results = scan_image_for_keywords(img_rgb)

    if not scan_results:
        print("  고시정보를 찾지 못했습니다.")
        return False

    # 감지된 키워드 출력
    all_bracket = set()
    for r in scan_results:
        all_bracket.update(r.get("bracket_hits", []))
    print(f"  감지 키워드: {', '.join(all_bracket)}")

    # 고시정보 영역 결정
    region = find_gosi_region(scan_results, img, padding)
    if not region:
        print("  고시정보 영역을 특정할 수 없습니다.")
        return False

    y_start, y_end = region
    print(f"  고시정보 영역: y={y_start}~{y_end} ({y_end - y_start}px)")

    os.makedirs(output_dir, exist_ok=True)
    base_name = img_path.stem

    if preview:
        preview_path = os.path.join(output_dir, f"{base_name}_preview.png")
        preview_region(img, region, preview_path)
    else:
        # 크롭 저장
        cropped = img_rgb.crop((0, y_start, img.width, y_end))
        filename = f"{base_name}_gosi.{fmt}"
        filepath = os.path.join(output_dir, filename)

        if fmt == "jpg":
            cropped.save(filepath, "JPEG", quality=95)
        else:
            cropped.save(filepath, "PNG")

        print(f"  저장: {filename} ({img.width}x{y_end - y_start}px)")

    return True


def main():
    parser = argparse.ArgumentParser(description="상세페이지 고시정보 자동 추출기")
    parser.add_argument("images", nargs="+", help="입력 이미지 경로 (여러 개 가능)")
    parser.add_argument("--output-dir", default="./output_gosi", help="출력 폴더")
    parser.add_argument("--format", choices=["png", "jpg"], default="png", help="출력 포맷")
    parser.add_argument("--padding", type=int, default=20, help="고시정보 영역 상하 패딩 (px)")
    parser.add_argument("--preview", action="store_true", help="감지 영역 미리보기만 수행")

    args = parser.parse_args()

    success = 0
    total = 0

    for img_arg in args.images:
        img_path = Path(img_arg)
        if not img_path.exists():
            print(f"파일 없음: {img_path}")
            continue
        total += 1
        if process_image(img_path, args.output_dir, args.format, args.padding, args.preview):
            success += 1

    print(f"\n{'='*50}")
    print(f"완료: {success}/{total}개 이미지에서 고시정보 추출")


if __name__ == "__main__":
    main()
