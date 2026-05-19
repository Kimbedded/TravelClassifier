"""
add_synthetic_junk.py — 정상 사진에서 합성 '삭제' 클래스 생성

전략:
- 정상 여행 사진 풀에서 random N장 추출 (default 500)
- 각 사진마다 1~2개의 망가짐 효과 적용 (랜덤 조합으로 다양성 확보)
- 결과를 별도 폴더로 저장 + 메타데이터 (어떤 효과 적용했는지) JSON 기록

망가짐 효과:
- motion_blur: 한 방향 컨볼루션 (스마트폰 흔들림 시뮬레이션)
- gaussian_blur: 등방성 블러 (초점 나감)
- gaussian_noise: 야간 센서 노이즈
- salt_pepper: 디지털 결함 노이즈
- underexpose: 어두움 (실내 노출 부족)
- overexpose: 너무 밝음 (역광)
- jpeg_artifact: 극저화질 압축 (quality 5~20)

사용법:
    python add_synthetic_junk.py \\
        --input data/normalized \\
        --output data/synthetic_junk \\
        --count 500 \\
        --seed 42
"""

import argparse
import io
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter
from torchvision.transforms import functional as TF
from tqdm import tqdm


# ─────────────────────────────────────────────────────
# 효과 함수들
# ─────────────────────────────────────────────────────
def motion_blur(img: Image.Image, intensity: float = 1.0) -> Image.Image:
    """랜덤 각도 모션 블러"""
    arr = np.array(img)
    kernel_size = int(15 + intensity * 20)
    kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    angle = random.uniform(0, 180)

    kernel = np.zeros((kernel_size, kernel_size))
    kernel[kernel_size // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((kernel_size / 2, kernel_size / 2), angle, 1)
    kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
    kernel = kernel / max(kernel.sum(), 1e-6)

    blurred = np.zeros_like(arr)
    for c in range(3):
        blurred[..., c] = cv2.filter2D(arr[..., c], -1, kernel)
    return Image.fromarray(blurred)


def gaussian_blur(img: Image.Image, intensity: float = 1.0) -> Image.Image:
    radius = 5 + intensity * 10   # 5~15
    return img.filter(ImageFilter.GaussianBlur(radius))


def gaussian_noise(img: Image.Image, intensity: float = 1.0) -> Image.Image:
    arr = np.array(img).astype(np.float32)
    sigma = 20 + intensity * 30   # 20~50
    noise = np.random.normal(0, sigma, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def salt_pepper(img: Image.Image, intensity: float = 1.0) -> Image.Image:
    arr = np.array(img)
    prob = 0.02 + intensity * 0.05   # 2~7% 픽셀
    mask = np.random.random(arr.shape[:2])
    arr[mask < prob / 2] = 0
    arr[mask > 1 - prob / 2] = 255
    return Image.fromarray(arr)


def underexpose(img: Image.Image, intensity: float = 1.0) -> Image.Image:
    factor = 0.35 - intensity * 0.20   # 0.15~0.35
    return TF.adjust_brightness(img, factor)


def overexpose(img: Image.Image, intensity: float = 1.0) -> Image.Image:
    factor = 2.5 + intensity * 1.5    # 2.5~4.0
    return TF.adjust_brightness(img, factor)


def jpeg_artifact(img: Image.Image, intensity: float = 1.0) -> Image.Image:
    quality = max(5, int(20 - intensity * 15))   # 5~20
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


EFFECT_FUNCTIONS = {
    "motion_blur": motion_blur,
    "gaussian_blur": gaussian_blur,
    "gaussian_noise": gaussian_noise,
    "salt_pepper": salt_pepper,
    "underexpose": underexpose,
    "overexpose": overexpose,
    "jpeg_artifact": jpeg_artifact,
}


def apply_random_junk(img: Image.Image):
    """1~2개 효과 랜덤 조합 적용"""
    n_effects = random.choices([1, 2], weights=[0.6, 0.4])[0]
    effects = random.sample(list(EFFECT_FUNCTIONS.keys()), n_effects)
    intensity = random.uniform(0.5, 1.0)   # 약~강 변형

    for effect in effects:
        img = EFFECT_FUNCTIONS[effect](img, intensity)

    return img, effects, intensity


# ─────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────
def main(input_dir: Path, output_dir: Path, count: int, seed: int):
    random.seed(seed)
    np.random.seed(seed)

    output_dir.mkdir(parents=True, exist_ok=True)

    all_paths = sorted(input_dir.glob("*.jpg"))
    if count > len(all_paths):
        print(f"[!] 요청 {count}장이 전체 {len(all_paths)}장보다 많음. 전체 사용.")
        selected = all_paths
    else:
        selected = random.sample(all_paths, count)

    print(f"전체 {len(all_paths)}장 중 {len(selected)}장 선택")

    metadata = []
    effect_counter = Counter()
    fail_count = 0

    for src in tqdm(selected, desc="합성 정크 생성"):
        try:
            img = Image.open(src).convert("RGB")
            junked, effects, intensity = apply_random_junk(img)

            dst = output_dir / f"synth_{src.stem}.jpg"
            junked.save(dst, "JPEG", quality=92)

            metadata.append({
                "filename": dst.name,
                "source": src.name,
                "effects": effects,
                "intensity": round(intensity, 2),
            })
            for e in effects:
                effect_counter[e] += 1
        except Exception as e:
            fail_count += 1
            print(f"[!] 실패: {src.name} → {e}")

    # 메타데이터 저장
    meta_path = output_dir / "synthetic_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    # 리포트
    print(f"\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"생성 완료: {len(metadata)}장 (실패 {fail_count})")
    print(f"메타데이터: {meta_path}")
    print(f"\n효과별 적용 횟수 (1장당 1~2개 효과):")
    for effect, cnt in effect_counter.most_common():
        print(f"  {effect:<18} {cnt:>4}회")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, help="정상 사진 폴더 (data/normalized)")
    parser.add_argument("--output", required=True, type=Path, help="합성 정크 저장 폴더")
    parser.add_argument("--count", type=int, default=500, help="생성할 장수 (default 500)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    main(args.input, args.output, args.count, args.seed)