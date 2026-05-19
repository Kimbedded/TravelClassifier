"""
clean_dataset.py — 여행 사진 데이터셋 정제 파이프라인

사용법:
    python clean_dataset.py --input data/raw --output data/normalized --report report.json

처리 순서:
1. 손상 파일 필터링 + 포맷 통일 (HEIC/WEBP/PNG → JPG)
2. EXIF 회전 보정 + RGB 변환
3. 사이즈/비율 필터링
4. pHash 기반 완전 중복 제거
5. 연사 그룹핑 + 베스트 추출 (sharp 1장 + blur 1장)
6. 256px short-side로 normalize 저장

의존성:
    pip install Pillow pillow-heif imagehash opencv-python tqdm
"""

import argparse
import json
import logging
import shutil
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from tqdm import tqdm

# HEIC 지원
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:
    HEIC_SUPPORTED = False
    logging.warning("pillow-heif 없음. HEIC 파일은 스킵됨. pip install pillow-heif")

# ─────────────────────────────────────────────────────
# 설정값 (필요 시 조정)
# ─────────────────────────────────────────────────────
MIN_SIDE = 480                  # 짧은 변 480px 미만 drop
MAX_ASPECT_RATIO = 3.0          # 가로세로 비율 3:1 초과 drop
PHASH_DUP_THRESHOLD = 4         # pHash 거리 ≤ 4면 완전 중복
BURST_TIME_THRESHOLD = 3        # 3초 이내 + 시각 유사 → 연사
BURST_HASH_THRESHOLD = 8        # 연사 판정용 pHash 거리
BLUR_THRESHOLD = 100            # Laplacian variance < 100 → 블러로 간주
TARGET_SHORT_SIDE = 256         # 최종 저장 해상도

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp"}

# ─────────────────────────────────────────────────────
# 통계 집계용
# ─────────────────────────────────────────────────────
class Stats:
    def __init__(self):
        self.total = 0
        self.dropped_corrupt = 0
        self.dropped_small = 0
        self.dropped_extreme_aspect = 0
        self.dropped_exact_duplicate = 0
        self.dropped_burst_redundant = 0
        self.kept = 0

    def to_dict(self):
        return {
            "input_total": self.total,
            "dropped_corrupt": self.dropped_corrupt,
            "dropped_small": self.dropped_small,
            "dropped_extreme_aspect": self.dropped_extreme_aspect,
            "dropped_exact_duplicate": self.dropped_exact_duplicate,
            "dropped_burst_redundant": self.dropped_burst_redundant,
            "kept": self.kept,
            "retention_rate": round(self.kept / max(self.total, 1) * 100, 2),
        }


# ─────────────────────────────────────────────────────
# Step 1~2: 파일 로드 + 검증
# ─────────────────────────────────────────────────────
def load_image(path: Path):
    """손상되지 않은 이미지를 EXIF 회전 적용 + RGB로 변환해서 반환"""
    try:
        with Image.open(path) as img:
            img.verify()
        img = Image.open(path)
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        return img
    except (UnidentifiedImageError, OSError, SyntaxError):
        return None


def get_exif_datetime(path: Path):
    """EXIF DateTimeOriginal 추출. 없으면 파일 mtime 사용."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            dt_str = exif.get(36867)  # DateTimeOriginal
            if dt_str:
                return datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    # fallback: file modification time
    return datetime.fromtimestamp(path.stat().st_mtime)


# ─────────────────────────────────────────────────────
# Step 3: 사이즈 필터
# ─────────────────────────────────────────────────────
def check_size(img):
    w, h = img.size
    if min(w, h) < MIN_SIDE:
        return "too_small"
    if max(w, h) / min(w, h) > MAX_ASPECT_RATIO:
        return "extreme_aspect"
    return "ok"


# ─────────────────────────────────────────────────────
# Step 4: pHash 중복 제거
# ─────────────────────────────────────────────────────
def compute_phash(img):
    return imagehash.phash(img, hash_size=16)


def deduplicate_exact(items, threshold=PHASH_DUP_THRESHOLD):
    """
    items: [(path, img, phash, datetime), ...]
    pHash 거리 ≤ threshold면 중복으로 판단, 첫 등장만 유지
    """
    kept = []
    kept_hashes = []
    dup_count = 0
    for path, img, phash, dt in items:
        is_dup = False
        for kh in kept_hashes:
            if (phash - kh) <= threshold:
                is_dup = True
                break
        if is_dup:
            dup_count += 1
        else:
            kept.append((path, img, phash, dt))
            kept_hashes.append(phash)
    return kept, dup_count


# ─────────────────────────────────────────────────────
# Step 5: 연사 그룹핑 + 베스트 추출
# ─────────────────────────────────────────────────────
def blur_score(path):
    """Laplacian variance — 클수록 sharp"""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0
    return cv2.Laplacian(img, cv2.CV_64F).var()


def group_bursts(items, time_thresh=BURST_TIME_THRESHOLD, hash_thresh=BURST_HASH_THRESHOLD):
    """시간순 정렬된 items를 burst 단위로 그룹핑"""
    items_sorted = sorted(items, key=lambda x: x[3])
    bursts = []
    current = [items_sorted[0]]
    for item in items_sorted[1:]:
        prev = current[-1]
        time_diff = (item[3] - prev[3]).total_seconds()
        hash_diff = item[2] - prev[2]
        if time_diff <= time_thresh and hash_diff <= hash_thresh:
            current.append(item)
        else:
            bursts.append(current)
            current = [item]
    bursts.append(current)
    return bursts


def pick_from_burst(burst):
    """
    Burst에서 최대 2장 추출:
    - 가장 sharp한 1장 (추천 후보)
    - blur < threshold인 것 중 가장 흔들린 1장 (삭제 후보, 있을 때만)
    """
    if len(burst) == 1:
        return [burst[0][0]]

    scored = [(item[0], blur_score(item[0])) for item in burst]
    scored.sort(key=lambda x: x[1], reverse=True)

    keep = [scored[0][0]]  # 가장 sharp
    # 흔들린 거 후보 추가
    blurry = [(p, s) for p, s in scored if s < BLUR_THRESHOLD]
    if blurry:
        # 가장 흔들린 것 (variance 최저)
        worst = min(blurry, key=lambda x: x[1])
        if worst[0] != scored[0][0]:
            keep.append(worst[0])
    return keep


# ─────────────────────────────────────────────────────
# Step 6: 최종 normalize 저장
# ─────────────────────────────────────────────────────
def normalize_save(src_path, dst_path, target_side=TARGET_SHORT_SIDE):
    img = load_image(src_path)
    if img is None:
        return False
    w, h = img.size
    scale = target_side / min(w, h)
    new_size = (int(w * scale), int(h * scale))
    img = img.resize(new_size, Image.BILINEAR)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst_path, "JPEG", quality=92, optimize=True)
    return True


# ─────────────────────────────────────────────────────
# 메인 파이프라인
# ─────────────────────────────────────────────────────
def run(input_dir: Path, output_dir: Path, report_path: Path):
    stats = Stats()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 입력 파일 수집
    all_paths = [
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    ]
    stats.total = len(all_paths)
    print(f"[1/5] 입력 파일 {stats.total}개 발견")

    # Step 1+2+3: 로드 + 검증 + 사이즈 필터
    print("[2/5] 손상/사이즈 필터링 + EXIF/pHash 계산 중...")
    valid_items = []  # (path, img, phash, datetime)
    for p in tqdm(all_paths):
        img = load_image(p)
        if img is None:
            stats.dropped_corrupt += 1
            continue
        size_result = check_size(img)
        if size_result == "too_small":
            stats.dropped_small += 1
            continue
        if size_result == "extreme_aspect":
            stats.dropped_extreme_aspect += 1
            continue
        phash = compute_phash(img)
        dt = get_exif_datetime(p)
        valid_items.append((p, img, phash, dt))

    print(f"  → 유효 파일 {len(valid_items)}개")

    # Step 4: 완전 중복 제거
    print("[3/5] pHash 완전 중복 제거 중...")
    valid_items, dup_count = deduplicate_exact(valid_items)
    stats.dropped_exact_duplicate = dup_count
    print(f"  → 중복 {dup_count}개 제거, {len(valid_items)}개 남음")

    # Step 5: 연사 그룹핑
    print("[4/5] 연사 그룹핑 + 베스트 추출 중...")
    bursts = group_bursts(valid_items)
    print(f"  → {len(bursts)}개 burst 그룹 (연사 포함)")

    final_paths = []
    burst_size_dist = defaultdict(int)
    for burst in bursts:
        burst_size_dist[len(burst)] += 1
        if len(burst) == 1:
            final_paths.append(burst[0][0])
        else:
            kept = pick_from_burst(burst)
            final_paths.extend(kept)
            stats.dropped_burst_redundant += len(burst) - len(kept)

    print(f"  → 연사에서 {stats.dropped_burst_redundant}장 추가 제거")
    print(f"  → Burst 크기 분포: {dict(sorted(burst_size_dist.items()))}")

    # Step 6: normalize 저장
    print("[5/5] 256px short-side로 normalize 저장 중...")
    for i, src_path in enumerate(tqdm(final_paths)):
        dst_path = output_dir / f"{i:05d}.jpg"
        if normalize_save(src_path, dst_path):
            stats.kept += 1

    # 리포트 저장
    report = stats.to_dict()
    report["burst_size_distribution"] = dict(sorted(burst_size_dist.items()))
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"입력 {stats.total} → 출력 {stats.kept} (유지율 {report['retention_rate']}%)")
    print(f"  손상 파일: {stats.dropped_corrupt}")
    print(f"  너무 작음: {stats.dropped_small}")
    print(f"  극단 비율: {stats.dropped_extreme_aspect}")
    print(f"  완전 중복: {stats.dropped_exact_duplicate}")
    print(f"  연사 중복: {stats.dropped_burst_redundant}")
    print(f"\n리포트 저장: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", default=Path("clean_report.json"), type=Path)
    args = parser.parse_args()
    run(args.input, args.output, args.report)