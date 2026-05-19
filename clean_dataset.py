"""
clean_dataset.py v2 — 메모리 누수 fix + 체크포인트 캐시

수정사항:
- 메모리 누수 fix: PIL Image를 리스트에 누적하지 않음 (8000장+ 처리 가능)
- 체크포인트 캐시: 중간에 죽어도 재실행 시 이어서 (.clean_cache.json)
- 파일별 try/except: 손상된 파일 1장이 전체 중단시키지 않음
- CIFS 환경 고려: 캐시 200개마다 flush
- thumbs/encoded-video 같은 Immich 메타 폴더 자동 제외

사용법:
    python clean_dataset.py --input data/raw --output data/normalized --report report.json

캐시 무시하고 처음부터 다시 하고 싶으면:
    rm .clean_cache.json
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import imagehash
from PIL import Image, ImageOps
from tqdm import tqdm

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    print("[!] pillow-heif 없음. HEIC 파일 스킵됨. pip install pillow-heif")

# ─────────────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────────────
MIN_SIDE = 480
MAX_ASPECT_RATIO = 3.0
PHASH_DUP_THRESHOLD = 4
BURST_TIME_THRESHOLD = 3
BURST_HASH_THRESHOLD = 8
BLUR_THRESHOLD = 100
TARGET_SHORT_SIDE = 256

EXCLUDE_DIRS = {"thumbs", "encoded-video", "profile", "backups"}
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp"}
CACHE_FILE = ".clean_cache.json"
CACHE_SAVE_INTERVAL = 200  # 200개마다 캐시 flush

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
# 메타데이터 계산 (메모리 안전, img 즉시 close)
# ─────────────────────────────────────────────────────
def compute_metadata(path: Path):
    """파일 1장의 phash + EXIF datetime 계산. img는 즉시 메모리에서 해제."""
    try:
        # Step 1: 검증 + 회전 + RGB
        img = Image.open(path)
        img.verify()
        img = Image.open(path)
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")

        # Step 2: 사이즈 체크
        w, h = img.size
        if min(w, h) < MIN_SIDE:
            img.close()
            return {"status": "too_small"}
        if max(w, h) / min(w, h) > MAX_ASPECT_RATIO:
            img.close()
            return {"status": "extreme_aspect"}

        # Step 3: pHash 계산 (이 작업 후 img 메모리 해제)
        phash = str(imagehash.phash(img, hash_size=16))
        img.close()
        del img  # 명시적 해제

        # Step 4: EXIF datetime (별도 open, 즉시 close)
        dt = None
        try:
            with Image.open(path) as img_exif:
                exif = img_exif.getexif()
                dt_str = exif.get(36867)  # DateTimeOriginal
                if dt_str:
                    dt = datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S")
        except Exception:
            pass
        if dt is None:
            dt = datetime.fromtimestamp(path.stat().st_mtime)

        return {"status": "ok", "phash": phash, "datetime": dt.isoformat()}

    except Exception as e:
        return {"status": "corrupt", "error": str(e)[:100]}


# ─────────────────────────────────────────────────────
# 캐시 I/O
# ─────────────────────────────────────────────────────
def load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cache(cache):
    tmp = CACHE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f)
    os.replace(tmp, CACHE_FILE)


# ─────────────────────────────────────────────────────
# 중복 제거
# ─────────────────────────────────────────────────────
def deduplicate_exact(items, threshold=PHASH_DUP_THRESHOLD):
    """items: [(path, phash, datetime)]"""
    kept = []
    kept_hashes = []
    dup_count = 0
    for path, phash, dt in items:
        is_dup = any((phash - kh) <= threshold for kh in kept_hashes)
        if is_dup:
            dup_count += 1
        else:
            kept.append((path, phash, dt))
            kept_hashes.append(phash)
    return kept, dup_count


# ─────────────────────────────────────────────────────
# 연사 그룹핑
# ─────────────────────────────────────────────────────
def blur_score(path):
    """Laplacian variance — 클수록 sharp"""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0
    return cv2.Laplacian(img, cv2.CV_64F).var()


def group_bursts(items, time_thresh=BURST_TIME_THRESHOLD, hash_thresh=BURST_HASH_THRESHOLD):
    """items: [(path, phash, datetime)] 시간순 정렬"""
    if not items:
        return []
    items_sorted = sorted(items, key=lambda x: x[2])
    bursts = []
    current = [items_sorted[0]]
    for item in items_sorted[1:]:
        prev = current[-1]
        time_diff = (item[2] - prev[2]).total_seconds()
        hash_diff = item[1] - prev[1]
        if time_diff <= time_thresh and hash_diff <= hash_thresh:
            current.append(item)
        else:
            bursts.append(current)
            current = [item]
    bursts.append(current)
    return bursts


def pick_from_burst(burst):
    """sharp 1장 + (있으면) blur 1장 선택"""
    if len(burst) == 1:
        return [burst[0][0]]

    scored = [(item[0], blur_score(item[0])) for item in burst]
    scored.sort(key=lambda x: x[1], reverse=True)

    keep = [scored[0][0]]
    blurry = [(p, s) for p, s in scored if s < BLUR_THRESHOLD]
    if blurry:
        worst = min(blurry, key=lambda x: x[1])
        if worst[0] != scored[0][0]:
            keep.append(worst[0])
    return keep


# ─────────────────────────────────────────────────────
# 저장
# ─────────────────────────────────────────────────────
def normalize_save(src_path, dst_path, target_side=TARGET_SHORT_SIDE):
    try:
        with Image.open(src_path) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            w, h = img.size
            scale = target_side / min(w, h)
            new_size = (int(w * scale), int(h * scale))
            img = img.resize(new_size, Image.BILINEAR)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(dst_path, "JPEG", quality=92, optimize=True)
        return True
    except Exception:
        return False


# ─────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────
def run(input_dir: Path, output_dir: Path, report_path: Path):
    stats = Stats()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 입력 수집 (EXCLUDE_DIRS 제외)
    all_paths = [
        p for p in input_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in VALID_EXTENSIONS
        and not any(part in EXCLUDE_DIRS for part in p.parts)
    ]
    stats.total = len(all_paths)
    print(f"[1/5] 입력 파일 {stats.total}개 발견")

    # 캐시 로드
    cache = load_cache()
    if cache:
        print(f"      캐시: {len(cache)}개 항목 (이전 실행에서)")

    # Step 2: 메타데이터 계산 (캐시 활용)
    print("[2/5] 손상/사이즈 필터링 + pHash/EXIF 계산 중...")
    valid_items = []

    try:
        for i, p in enumerate(tqdm(all_paths)):
            key = str(p.resolve())

            if key in cache:
                meta = cache[key]
            else:
                meta = compute_metadata(p)
                cache[key] = meta
                if (i + 1) % CACHE_SAVE_INTERVAL == 0:
                    save_cache(cache)

            status = meta.get("status")
            if status == "corrupt":
                stats.dropped_corrupt += 1
            elif status == "too_small":
                stats.dropped_small += 1
            elif status == "extreme_aspect":
                stats.dropped_extreme_aspect += 1
            elif status == "ok":
                phash = imagehash.hex_to_hash(meta["phash"])
                dt = datetime.fromisoformat(meta["datetime"])
                valid_items.append((p, phash, dt))
    except KeyboardInterrupt:
        print("\n[!] 중단됨. 캐시 저장하고 종료. 다시 실행하면 이어서 진행됨.")
        save_cache(cache)
        sys.exit(1)

    save_cache(cache)
    print(f"  → 유효 {len(valid_items)}개")

    # Step 3: 완전 중복 제거
    print("[3/5] pHash 완전 중복 제거 중...")
    valid_items, dup_count = deduplicate_exact(valid_items)
    stats.dropped_exact_duplicate = dup_count
    print(f"  → 중복 {dup_count}개 제거, {len(valid_items)}개 남음")

    # Step 4: 연사 그룹핑
    print("[4/5] 연사 그룹핑 + 베스트 추출 중...")
    bursts = group_bursts(valid_items)
    print(f"  → {len(bursts)}개 burst 그룹")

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

    print(f"  → 연사 정리로 {stats.dropped_burst_redundant}장 추가 제거")
    print(f"  → Burst 크기 분포 (상위): {dict(list(sorted(burst_size_dist.items()))[:10])}")

    # Step 5: normalize 저장
    print(f"[5/5] {len(final_paths)}장 normalize 저장 중...")
    for i, src_path in enumerate(tqdm(final_paths)):
        dst_path = output_dir / f"{i:05d}.jpg"
        if normalize_save(src_path, dst_path):
            stats.kept += 1

    # 리포트
    report = stats.to_dict()
    report["burst_size_distribution"] = dict(sorted(burst_size_dist.items()))
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"입력 {stats.total} → 출력 {stats.kept} (유지율 {report['retention_rate']}%)")
    print(f"  손상: {stats.dropped_corrupt}, 작음: {stats.dropped_small}, 극단비율: {stats.dropped_extreme_aspect}")
    print(f"  완전중복: {stats.dropped_exact_duplicate}, 연사중복: {stats.dropped_burst_redundant}")
    print(f"\n리포트: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", default=Path("report.json"), type=Path)
    args = parser.parse_args()
    run(args.input, args.output, args.report)