"""
gpt4o_labeler.py — 본 라벨링 (6-class multi-label + IQA + delete_reason)

처리 전략:
- 여행 사진 (data/normalized): GPT-4o-mini로 분류 + IQA 점수
- 진짜 정크 (data/junk_only): GPT 호출 없이 강제 라벨 (categories=["삭제"], iqa=0.1)
- 합성 정크 (data/synthetic_junk): GPT 호출 없이 강제 라벨 (categories=["삭제"], iqa=0.05)

비용 예상 (detail=high, 8000장 기준): 약 $1.0

사용법:
    export OPENAI_API_KEY="sk-..."
    python gpt4o_labeler.py \\
        --travel data/normalized \\
        --junk data/junk_only \\
        --synthetic data/synthetic_junk \\
        --output labels.jsonl \\
        --detail high \\
        --concurrency 5

캐시: .labeler_cache.json (성공한 호출 skip, 에러는 자동 재시도)
"""

import argparse
import asyncio
import base64
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

try:
    import openai
    from openai import AsyncOpenAI
except ImportError:
    sys.exit("openai 패키지 필요: pip install openai")

from tqdm.asyncio import tqdm_asyncio

CACHE_FILE = ".labeler_cache.json"
MAX_RETRIES = 5
PERMANENT_ERROR_FLAG = None

SYSTEM_PROMPT = """이 여행 사진을 분류해. JSON으로만 응답:

{
  "categories": [string],
  "iqa_score": float,
  "delete_reason": string | null
}

categories (최소 1개 선택, multi-label 가능):
- "풍경/도시": 자연 풍경, 도시 전경, 건물, 거리, 야경
- "인물/셀카": 사람이 중심 또는 정면, 셀카, 단체 사진
- "음식/카페": 음식, 음료, 카페 내부, 디저트
- "액티비티": 활동 중 (스포츠, 놀이기구, 체험 진행 중인 모습)
- "일반": 위 4개 중 명확하지 않지만 평범한 멀쩡한 사진
- "삭제": 스크린샷, 영수증, 문서, 짤, 명백히 망친 사진

규칙:
- "삭제"는 다른 카테고리와 mutually exclusive (단독 선택만)
- "일반"은 추천 4개와 함께 가능 (예: ["풍경/도시", "일반"] = 평범한 풍경)
- 풍경+인물 동시 가능 (예: 인물 있는 풍경)

iqa_score (0.0~1.0): 기술적 품질만 평가, 미적 평가 아님
- 1.0: 선명, 잘 노출, 안정된 구도
- 0.7~0.9: 일반적 품질
- 0.4~0.6: 약간 흔들림 또는 노출 부족
- 0.0~0.3: 심하게 망친 사진 (강한 블러, 극단 노출, 초점 실패)
- 야간 long exposure(별, 은하수)는 의도된 촬영이므로 점수 깎지 말 것

delete_reason (categories에 "삭제" 있을 때만, 그 외 null):
- "blur" | "out_of_focus" | "screenshot" | "receipt" | "document" | "dark" | "duplicate"
"""


def load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cache(cache):
    tmp = CACHE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f, ensure_ascii=False)
    os.replace(tmp, CACHE_FILE)


async def label_one(client, img_path, semaphore, detail):
    global PERMANENT_ERROR_FLAG

    async with semaphore:
        if PERMANENT_ERROR_FLAG:
            return str(img_path.resolve()), {"error": f"aborted: {PERMANENT_ERROR_FLAG}"}

        try:
            with open(img_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
        except Exception as e:
            return str(img_path.resolve()), {"error": f"file_read: {str(e)[:80]}"}

        for attempt in range(MAX_RETRIES):
            try:
                r = await client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{b64}",
                                    "detail": detail,
                                }
                            }
                        ]}
                    ],
                    response_format={"type": "json_object"},
                    max_tokens=150,
                    temperature=0.1,
                )
                result = json.loads(r.choices[0].message.content)
                # 검증: categories 필수
                if not isinstance(result.get("categories"), list) or len(result["categories"]) == 0:
                    raise ValueError("invalid categories")
                return str(img_path.resolve()), result

            except openai.RateLimitError as e:
                if "insufficient_quota" in str(e).lower() or "billing" in str(e).lower():
                    PERMANENT_ERROR_FLAG = "insufficient_quota"
                    return str(img_path.resolve()), {"error": "insufficient_quota"}
                await asyncio.sleep((2 ** attempt) + random.uniform(0, 1))
                continue
            except openai.AuthenticationError:
                PERMANENT_ERROR_FLAG = "auth_error"
                return str(img_path.resolve()), {"error": "auth_error"}
            except (openai.APIConnectionError, openai.APITimeoutError):
                await asyncio.sleep((2 ** attempt) + random.uniform(0, 1))
                continue
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(1)
                    continue
                return str(img_path.resolve()), {"error": f"other: {str(e)[:80]}"}

        return str(img_path.resolve()), {"error": "max_retries"}


async def label_travel(travel_dir: Path, detail: str, concurrency: int):
    """여행 사진을 GPT로 라벨링"""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        sys.exit("OPENAI_API_KEY 환경변수 설정 필요")

    client = AsyncOpenAI(api_key=api_key)
    semaphore = asyncio.Semaphore(concurrency)
    cache = load_cache()

    all_paths = sorted(travel_dir.glob("*.jpg"))
    new_paths = [
        p for p in all_paths
        if str(p.resolve()) not in cache
        or cache.get(str(p.resolve()), {}).get("error")
    ]

    print(f"[여행 사진 GPT 라벨링]")
    print(f"  전체 {len(all_paths)}장, 캐시 skip {len(all_paths) - len(new_paths)}장, 처리 {len(new_paths)}장")
    print(f"  detail={detail}, concurrency={concurrency}\n")

    if new_paths:
        chunk_size = 50
        total = (len(new_paths) + chunk_size - 1) // chunk_size
        for i in range(0, len(new_paths), chunk_size):
            if PERMANENT_ERROR_FLAG:
                print(f"\n[!] 영구 에러 ({PERMANENT_ERROR_FLAG}). 중단.")
                break

            chunk = new_paths[i:i+chunk_size]
            tasks = [label_one(client, p, semaphore, detail) for p in chunk]
            results = await tqdm_asyncio.gather(
                *tasks,
                desc=f"청크 {i//chunk_size+1}/{total}",
                leave=False,
            )
            for path_str, result in results:
                cache[path_str] = result
            save_cache(cache)

    return cache, all_paths


def force_label_junk(junk_dir: Path, iqa_score: float, delete_reason: str, label_source: str):
    """정크 폴더의 모든 사진을 강제로 '삭제' 라벨"""
    if not junk_dir or not junk_dir.exists():
        return {}

    forced = {}
    for p in junk_dir.glob("*.jpg"):
        forced[str(p.resolve())] = {
            "categories": ["삭제"],
            "iqa_score": iqa_score,
            "delete_reason": delete_reason,
            "_source": label_source,   # "forced_real" | "forced_synthetic"
        }
    return forced


def write_jsonl(output_jsonl: Path, all_labels: dict, valid_paths: set):
    """라벨을 JSONL로 저장 + 분포 계산"""
    written = 0
    errors = 0
    cat_counter = Counter()
    source_counter = Counter()
    iqa_buckets = Counter()

    with open(output_jsonl, "w", encoding="utf-8") as f:
        for path_str, result in all_labels.items():
            if path_str not in valid_paths:
                continue
            if result.get("error"):
                errors += 1
                continue

            categories = result.get("categories", [])
            iqa = float(result.get("iqa_score", 0.5))
            entry = {
                "path": path_str,
                "categories": categories,
                "iqa_score": iqa,
                "delete_reason": result.get("delete_reason"),
                "source": result.get("_source", "gpt"),
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            written += 1

            for c in categories:
                cat_counter[c] += 1
            source_counter[entry["source"]] += 1

            # IQA 버킷
            if iqa < 0.3: iqa_buckets["0.0-0.3"] += 1
            elif iqa < 0.5: iqa_buckets["0.3-0.5"] += 1
            elif iqa < 0.7: iqa_buckets["0.5-0.7"] += 1
            elif iqa < 0.9: iqa_buckets["0.7-0.9"] += 1
            else: iqa_buckets["0.9-1.0"] += 1

    return written, errors, cat_counter, source_counter, iqa_buckets


def compute_pos_weights(cat_counter: Counter, total: int):
    """BCE pos_weight 자동 계산"""
    classes = ["풍경/도시", "인물/셀카", "음식/카페", "액티비티", "일반", "삭제"]
    weights = {}
    for c in classes:
        pos = cat_counter.get(c, 1)  # zero division 방지
        neg = total - pos
        weights[c] = round(neg / pos, 2)
    return weights


async def main(args):
    # 1. 여행 사진 GPT 라벨링
    cache, travel_paths = await label_travel(args.travel, args.detail, args.concurrency)

    # 2. 정크 강제 라벨
    forced = {}
    forced.update(force_label_junk(args.junk, iqa_score=0.10,
                                   delete_reason="screenshot", label_source="forced_real"))
    forced.update(force_label_junk(args.synthetic, iqa_score=0.05,
                                   delete_reason="blur", label_source="forced_synthetic"))

    # 3. 합치기 (강제 라벨이 cache 덮어씀)
    all_labels = dict(cache)
    all_labels.update(forced)

    # 4. JSONL 저장 (유효 경로만)
    valid_paths = set(str(p.resolve()) for p in travel_paths)
    if args.junk and args.junk.exists():
        valid_paths.update(str(p.resolve()) for p in args.junk.glob("*.jpg"))
    if args.synthetic and args.synthetic.exists():
        valid_paths.update(str(p.resolve()) for p in args.synthetic.glob("*.jpg"))

    written, errors, cat_counter, source_counter, iqa_buckets = write_jsonl(
        args.output, all_labels, valid_paths
    )

    # 5. 리포트
    print(f"\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"총 라벨: {written}장 (에러 {errors})")
    print(f"출력: {args.output}\n")

    print("소스별:")
    for src, cnt in source_counter.most_common():
        print(f"  {src:<20} {cnt:>5}장")

    print("\n카테고리 분포 (multi-label, 중복 카운트):")
    for cat in ["풍경/도시", "인물/셀카", "음식/카페", "액티비티", "일반", "삭제"]:
        cnt = cat_counter.get(cat, 0)
        pct = cnt / max(written, 1) * 100
        print(f"  {cat:<10} {cnt:>5}장  ({pct:5.1f}%)")

    print("\nIQA 점수 분포:")
    for bucket in ["0.0-0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9", "0.9-1.0"]:
        print(f"  {bucket}: {iqa_buckets.get(bucket, 0):>5}장")

    # BCE pos_weight 자동 계산
    print("\nBCE pos_weight (학습 시 사용):")
    weights = compute_pos_weights(cat_counter, written)
    print("  pos_weight = torch.tensor([")
    for c in ["풍경/도시", "인물/셀카", "음식/카페", "액티비티", "일반", "삭제"]:
        print(f"      {weights[c]:>6.2f},   # {c}")
    print("  ])")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--travel", required=True, type=Path, help="여행 사진 폴더")
    parser.add_argument("--junk", type=Path, default=None, help="진짜 정크 폴더")
    parser.add_argument("--synthetic", type=Path, default=None, help="합성 정크 폴더")
    parser.add_argument("--output", required=True, type=Path, help="labels.jsonl 경로")
    parser.add_argument("--detail", choices=["low", "high"], default="high")
    parser.add_argument("--concurrency", type=int, default=5)
    args = parser.parse_args()

    asyncio.run(main(args))