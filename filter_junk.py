"""
filter_junk.py v2 — retry + 지수 백오프 추가

v1 → v2 변경:
- Rate limit 에러 시 자동 backoff + 재시도 (최대 5회)
- 네트워크 일시 끊김도 자동 재시도
- concurrency 기본값 5로 낮춤 (Tier 1 안전 범위)
- 에러 분류 더 명확히 (캐시에서 어떤 에러인지 식별 가능)
- 영구 실패 (quota 부족 등)는 즉시 중단하고 사용자에게 알림

사용법은 v1과 동일:
    python filter_junk.py --input data/normalized_orphan --output data/junk_only --max-count 1000 --concurrency 5

v1 캐시(.junk_filter_cache.json)에서 에러로 기록된 항목은 자동으로 재시도됨.
"""

import argparse
import asyncio
import base64
import json
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

try:
    import openai
    from openai import AsyncOpenAI
except ImportError:
    sys.exit("openai 패키지 필요: pip install openai")

from tqdm.asyncio import tqdm_asyncio
from tqdm import tqdm

SYSTEM_PROMPT = """이 사진이 명백한 '정크/삭제 후보'인지 판단해. JSON으로만 응답:

{"is_junk": true/false, "category": "screenshot"|"receipt"|"document"|"meme"|"qr_code"|"chat_capture"|"misc_junk"|null}

is_junk=true (이 중 하나라도 해당):
- 스크린샷 (앱 화면, 웹페이지, 채팅창 캡처)
- 영수증, 명세서, 문서, 명함, 메뉴판 사진
- 짤/밈/이모티콘 이미지
- QR코드, 바코드만 찍힌 사진
- 명백히 망친 사진 (새까만 화면, 손가락이 화면 절반 가림)

is_junk=false (정크 아님):
- 사람이 자연스럽게 나오는 사진 (셀카, 단체, 친구 사진) ← 정크 아님
- 일상 풍경, 음식 사진, 동물 사진
- 평범하지만 멀쩡한 사진
- 약간 흔들린 사진 (심각하지 않으면)

애매하면 false."""

CACHE_FILE = ".junk_filter_cache.json"
MAX_RETRIES = 5
PERMANENT_ERROR_FLAG = None  # 영구 에러 발생 시 set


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


async def classify_one(client, img_path, semaphore):
    """단일 이미지 분류. retry + 지수 백오프 포함."""
    global PERMANENT_ERROR_FLAG

    async with semaphore:
        # 영구 에러 발생했으면 바로 실패 처리 (다른 task 빨리 정리)
        if PERMANENT_ERROR_FLAG:
            return str(img_path.resolve()), {
                "is_junk": False, "category": None,
                "error": f"aborted_due_to: {PERMANENT_ERROR_FLAG}"
            }

        try:
            with open(img_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
        except Exception as e:
            return str(img_path.resolve()), {
                "is_junk": False, "category": None,
                "error": f"file_read_error: {str(e)[:80]}"
            }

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
                                    "detail": "low",
                                }
                            }
                        ]}
                    ],
                    response_format={"type": "json_object"},
                    max_tokens=60,
                    temperature=0.1,
                )
                return str(img_path.resolve()), json.loads(r.choices[0].message.content)

            except openai.RateLimitError as e:
                # 잔액 부족 vs 진짜 rate limit 구분
                err_msg = str(e).lower()
                if "insufficient_quota" in err_msg or "billing" in err_msg:
                    PERMANENT_ERROR_FLAG = "insufficient_quota"
                    return str(img_path.resolve()), {
                        "is_junk": False, "category": None,
                        "error": "insufficient_quota (결제정보/잔액 확인 필요)"
                    }
                # 진짜 rate limit → backoff
                wait = (2 ** attempt) + random.uniform(0, 1)
                await asyncio.sleep(wait)
                continue

            except openai.AuthenticationError as e:
                PERMANENT_ERROR_FLAG = "auth_error"
                return str(img_path.resolve()), {
                    "is_junk": False, "category": None,
                    "error": "auth_error (API 키 확인 필요)"
                }

            except (openai.APIConnectionError, openai.APITimeoutError) as e:
                wait = (2 ** attempt) + random.uniform(0, 1)
                await asyncio.sleep(wait)
                continue

            except Exception as e:
                # JSON 파싱 실패 등
                err_str = str(e)[:80]
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(1)
                    continue
                return str(img_path.resolve()), {
                    "is_junk": False, "category": None,
                    "error": f"other: {err_str}"
                }

        return str(img_path.resolve()), {
            "is_junk": False, "category": None,
            "error": "max_retries_exceeded"
        }


async def process(input_dir: Path, output_dir: Path, max_count: int, concurrency: int):
    global PERMANENT_ERROR_FLAG

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        sys.exit("OPENAI_API_KEY 환경변수 설정 필요")

    client = AsyncOpenAI(api_key=api_key)
    semaphore = asyncio.Semaphore(concurrency)
    cache = load_cache()

    all_paths = sorted([p for p in input_dir.glob("*.jpg")])
    print(f"입력: {len(all_paths)}장")

    # 캐시에서 성공한 것만 skip, 에러 있는 건 재시도
    new_paths = []
    cached_ok = 0
    cached_err = 0
    for p in all_paths:
        key = str(p.resolve())
        if key in cache:
            if cache[key].get("error"):
                new_paths.append(p)  # 에러는 재시도
                cached_err += 1
            else:
                cached_ok += 1
        else:
            new_paths.append(p)
    print(f"캐시 성공 {cached_ok}장 (skip), 캐시 에러 {cached_err}장 (재시도), 신규 {len(new_paths)-cached_err}장")
    print(f"concurrency={concurrency}, max_retries={MAX_RETRIES}\n")

    if new_paths:
        chunk_size = 50
        total_chunks = (len(new_paths) + chunk_size - 1) // chunk_size
        for i in range(0, len(new_paths), chunk_size):
            if PERMANENT_ERROR_FLAG:
                print(f"\n[!] 영구 에러 감지: {PERMANENT_ERROR_FLAG}. 처리 중단.")
                break

            chunk = new_paths[i:i+chunk_size]
            tasks = [classify_one(client, p, semaphore) for p in chunk]
            chunk_results = await tqdm_asyncio.gather(
                *tasks,
                desc=f"청크 {i//chunk_size + 1}/{total_chunks}",
                leave=False,
            )
            for path_str, result in chunk_results:
                cache[path_str] = result
            save_cache(cache)

    # 분석
    junk_paths = []
    category_counter = Counter()
    error_counter = Counter()

    for p in all_paths:
        result = cache.get(str(p.resolve()), {})
        if result.get("error"):
            err = result["error"].split(":")[0][:30]
            error_counter[err] += 1
            continue
        if result.get("is_junk"):
            junk_paths.append(p)
            category_counter[result.get("category") or "unknown"] += 1

    print(f"\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"전체: {len(all_paths)}장")
    print(f"정크 판정: {len(junk_paths)}장 ({len(junk_paths)/max(len(all_paths),1)*100:.1f}%)")
    print(f"에러 총: {sum(error_counter.values())}장")

    if error_counter:
        print(f"\n에러 분류:")
        for err, cnt in error_counter.most_common():
            print(f"  {cnt:>5}장: {err}")

    print(f"\n정크 카테고리:")
    for cat, cnt in category_counter.most_common():
        print(f"  {cat:<15} {cnt:>5}장")

    if max_count and len(junk_paths) > max_count:
        random.seed(42)
        random.shuffle(junk_paths)
        junk_paths = junk_paths[:max_count]
        print(f"\n→ {max_count}장으로 random sampling 후 cap")

    output_dir.mkdir(parents=True, exist_ok=True)
    for src in tqdm(junk_paths, desc="복사 중"):
        dst = output_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)

    print(f"\n완료: {output_dir}에 {len(junk_paths)}장")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-count", type=int, default=1000)
    parser.add_argument("--concurrency", type=int, default=5)   # v2: 기본값 낮춤
    args = parser.parse_args()

    asyncio.run(process(args.input, args.output, args.max_count, args.concurrency))