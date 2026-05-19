"""
fetch_all_albums.py — Immich의 모든 앨범 사진을 로컬 작업 폴더로 모으기 (심볼릭 링크)

전제:
- Immich library 폴더가 CIFS로 호스트에 마운트되어 있음
- 같은 사진이 여러 앨범에 들어있어도 1회만 처리 (asset ID 기준 dedupe)
- 비디오는 제외 (이미지만)

사용법:
    export IMMICH_API_KEY="네_API_키"
    python fetch_all_albums.py

사전 확인:
1. API 키 발급: Immich Web → Account Settings → API Keys
2. CIFS prefix 매핑 확인:
   docker exec immich_server ls /data/library
   ls /mnt/cifs/immich/library          # 또는 본인 마운트 경로
   → 두 결과가 같아야 함 (admin/ 또는 user UUID 폴더 보임)
3. 아래 CONTAINER_PREFIX, HOST_PREFIX 값 수정
"""



import os
import sys
import requests
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

# ─────────────────────────────────────────────────────
# 설정 (본인 환경에 맞게 수정)
# ─────────────────────────────────────────────────────
IMMICH_URL = "http://192.168.0.200:2283"           # 본인 Immich 주소
API_KEY = os.environ.get("IMMICH_API_KEY")
# 설정 영역 (HOST_PREFIX, OUTPUT_DIR 옆에)
EXCLUDE_KEYWORDS = ["은하수"]   # 앨범 이름에 이 단어 들어있으면 스킵 (부분 일치)
# 컨테이너 내부 경로 ↔ 호스트 CIFS 마운트 경로
CONTAINER_PREFIX = "/usr/src/app/upload/library"                 # 컨테이너 내부 (보통 고정)
HOST_PREFIX = "/mnt/nas/library"           # 본인 CIFS 마운트 경로로 수정

OUTPUT_DIR = Path("data/raw")
# ─────────────────────────────────────────────────────


HEADERS = {"x-api-key": API_KEY, "Accept": "application/json"}


def list_albums():
    r = requests.get(f"{IMMICH_URL}/api/albums", headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def get_album_assets(album_id):
    r = requests.get(
        f"{IMMICH_URL}/api/albums/{album_id}",
        headers=HEADERS,
        params={"withoutAssets": "false"},
        timeout=60,
    )
    r.raise_for_status()
    return r.json().get("assets", [])


def sanitize(name):
    """파일/폴더명에 쓸 수 없는 문자 제거"""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    albums = list_albums()
    print(f"총 {len(albums)}개 앨범 발견\n")

    seen_ids = set()
    missing_files = []
    per_album_count = defaultdict(int)
    duplicates_across_albums = 0

    for album in albums:
        album_name = album["albumName"]
        print(f"▶ {album_name} (총 {album['assetCount']}장)")

        if any(kw in album_name for kw in EXCLUDE_KEYWORDS):
            print(f"⏭ 스킵: {album_name}")
            continue

        try:
            assets = get_album_assets(album["id"])
        except Exception as e:
            print(f"  스킵 (API 에러): {e}")
            continue

        images = [a for a in assets if a.get("type") == "IMAGE"]

        for asset in tqdm(images, desc="  처리 중", leave=False):
            asset_id = asset["id"]

            if asset_id in seen_ids:
                duplicates_across_albums += 1
                continue
            seen_ids.add(asset_id)

            # 컨테이너 경로 → 호스트 경로 변환
            container_path = asset["originalPath"]
            if not container_path.startswith(CONTAINER_PREFIX):
                print(f"  경로 prefix 안 맞음: {container_path}")
                continue
            host_path = container_path.replace(CONTAINER_PREFIX, HOST_PREFIX, 1)

            if not os.path.exists(host_path):
                missing_files.append(host_path)
                continue

            # 심볼릭 링크 생성 (앨범명 prefix + asset ID + 원본 파일명)
            safe_album = sanitize(album_name)[:30]
            orig_name = sanitize(asset["originalFileName"])
            link_name = f"{safe_album}__{asset_id[:8]}_{orig_name}"
            link_path = OUTPUT_DIR / link_name

            if not link_path.exists():
                os.symlink(host_path, link_path)
                per_album_count[album_name] += 1

    # 최종 리포트
    print("\n" + "━" * 50)
    print(f"총 유니크 사진: {len(seen_ids)}장")
    print(f"앨범 간 중복 (스킵됨): {duplicates_across_albums}장")
    print(f"파일 없음 (경로 매핑 오류 가능): {len(missing_files)}장")
    print(f"\n앨범별 신규 추가:")
    for name, cnt in sorted(per_album_count.items(), key=lambda x: -x[1]):
        print(f"  {cnt:>5}장  {name}")

    if missing_files:
        print(f"\n⚠️ 못 찾은 파일 샘플 5개:")
        for p in missing_files[:5]:
            print(f"  {p}")
        print(f"→ CONTAINER_PREFIX / HOST_PREFIX 설정 확인 필요")


if __name__ == "__main__":
    main()