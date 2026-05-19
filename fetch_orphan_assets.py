import os
import json
import requests
from pathlib import Path
from dotenv import load_dotenv

# .env 파일 또는 시스템 환경 변수 로드
load_dotenv()

# [수정] 제공해주신 세팅 파라미터 반영
IMMICH_URL = "http://192.168.0.200:2283"
API_KEY = os.environ.get("IMMICH_API_KEY", "YOUR_IMMICH_API_KEY")

# [수정] 경로 매핑 및 출력 디렉토리 설정
CONTAINER_PREFIX = "/usr/src/app/upload/library"
HOST_PREFIX = "/mnt/nas/library"
OUTPUT_DIR = Path("data/raw_orphans")

HEADERS = {
    "Accept": "application/json",
    "x-api-key": API_KEY,
    "Content-Type": "application/json"
}

def get_album_member_ids():
    """모든 앨범에 속한 사진(Asset)의 ID를 수집합니다."""
    print(" 앨범 목록을 가져오는 중...")
    try:
        response = requests.get(f"{IMMICH_URL}/api/albums", headers=HEADERS)
        response.raise_for_status()
        albums = response.json()
    except requests.exceptions.RequestException as e:
        print(f"❌ 앨범 목록 조회 실패: {e}")
        return set()

    member_ids = set()
    print(f" 총 {len(albums)}개의 앨범에서 사진 ID 추출 시작...")
    
    for album in albums:
        album_id = album['id']
        album_name = album.get('albumName', '이름 없는 앨범')
        
        try:
            detail_res = requests.get(
                f"{IMMICH_URL}/api/albums/{album_id}",
                headers=HEADERS,
                params={"withoutAssets": "false"}
            )
            detail_res.raise_for_status()
            detail = detail_res.json()
            
            assets = detail.get("assets", [])
            for asset in assets:
                member_ids.add(asset["id"])
                
        except requests.exceptions.RequestException as e:
            print(f"⚠️ 앨범 '{album_name}'({album_id}) 상세 조회 실패: {e}")
            continue
            
    print(f" 앨범에 소속된 유니크 사진 수: {len(member_ids)}장")
    return member_ids

def get_orphan_assets(member_ids, limit=2000):
    """앨범에 속하지 않은 무소속 사진(Orphan Assets)을 검색합니다."""
    print(f" 무소속 사진 탐색 시작 (최대 목표: {limit}장)...")
    orphans = []
    page = 1
    
    while len(orphans) < limit:
        try:
            response = requests.post(
                f"{IMMICH_URL}/api/search/metadata",
                headers=HEADERS,
                json={
                    "type": "IMAGE", 
                    "page": page, 
                    "size": 250,
                    "withDeleted": False
                }
            )
            response.raise_for_status()
            search_result = response.json()
        except requests.exceptions.RequestException as e:
            print(f"❌ 메타데이터 검색 API 호출 실패 (Page {page}): {e}")
            break

        assets_data = search_result.get("assets", {})
        items = assets_data.get("items", [])
        
        if not items:
            print(" 더 이상 가져올 사진 데이터가 없습니다.")
            break
            
        for asset in items:
            if asset["id"] not in member_ids:
                orphans.append(asset)
                if len(orphans) >= limit:
                    break
                    
        print(f"   [Page {page}] 현재까지 찾은 무소속 사진: {len(orphans)}장")
        
        if not assets_data.get("nextPage"):
            print(" 마지막 페이지에 도달했습니다.")
            break
            
        page += 1
        
    return orphans[:limit]

def create_symlinks(orphan_assets):
    """컨테이너 경로를 호스트 CIFS 마운트 경로로 변환하여 심볼릭 링크를 생성합니다."""
    # 저장할 디렉토리 생성 (data/raw)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n 📂 심볼릭 링크 생성 시작 -> Target: '{OUTPUT_DIR}'")
    
    success_count = 0
    fail_count = 0
    
    for asset in orphan_assets:
        container_path = asset.get("originalPath")
        asset_id = asset.get("id")
        
        if not container_path:
            fail_count += 1
            continue
            
        # [핵심 수정] 컨테이너 내부 경로를 GPU 서버가 접근 가능한 호스트 CIFS 경로로 변환
        if container_path.startswith(CONTAINER_PREFIX):
            src_path = container_path.replace(CONTAINER_PREFIX, HOST_PREFIX, 1)
        else:
            # 혹시 library 폴더 외부에 있는 경우 예외 처리
            print(f"⚠️ 예상외의 경로 패턴 발견 (패스): {container_path}")
            fail_count += 1
            continue
            
        # 파일명 및 확장자 유지하여 링크 저장 경로 생성
        file_name = os.path.basename(src_path)
        dst_path = OUTPUT_DIR / f"{asset_id}_{file_name}"
        
        # 호스트 마운트 경로에 파일이 진짜 존재하는지 검증
        if not os.path.exists(src_path):
            print(f"❌ 변환된 호스트 경로에 파일이 없음 (CIFS 마운트 확인 필요): {src_path}")
            fail_count += 1
            continue
            
        try:
            if dst_path.is_symlink() or dst_path.exists():
                dst_path.unlink()
                
            os.symlink(src_path, dst_path)
            success_count += 1
        except Exception as e:
            print(f"⚠️ 심볼릭 링크 생성 실패 ({file_name}): {e}")
            fail_count += 1

    print(f" 심볼릭 링크 생성 완료! (성공: {success_count}장, 실패/미접근: {fail_count}장)")

if __name__ == "__main__":
    if not API_KEY or API_KEY == "YOUR_IMMICH_API_KEY":
        print("❌ 실행 실패: IMMICH_API_KEY 환경 변수가 설정되지 않았습니다.")
        exit(1)

    print("=== Immich 무소속 사진 추출 및 CIFS 경로 변환 Symlink 파이프라인 ===")
    print(f" 대상 서버: {IMMICH_URL}")
    print(f" 경로 변환: {CONTAINER_PREFIX} ➔ {HOST_PREFIX}")
    
    # 1. 앨범 소속 ID 수집
    album_asset_ids = get_album_member_ids()
    
    # 2. 무소속 사진 수집
    TARGET_LIMIT = 2000
    orphan_list = get_orphan_assets(album_asset_ids, limit=TARGET_LIMIT)
    
    # 3. 경로 치환 및 심볼릭 링크 연결 수행
    if orphan_list:
        create_symlinks(orphan_list)
    else:
        print(" 처리할 무소속 사진이 존재하지 않습니다.")
        
    print("\n=== 모든 작업이 완료되었습니다 ===")