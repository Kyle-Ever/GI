"""
ReIDモデルダウンロードスクリプト
osnet_x1_0_msmt17.ptをGoogle Driveから自動ダウンロード
"""

import os
import sys
import requests
from pathlib import Path


def download_file_from_google_drive(file_id: str, destination: str):
    """
    Google DriveからファイルをダウンロードするURL
    
    Args:
        file_id: Google DriveのファイルID
        destination: 保存先のパス
    """
    # ダウンロード用のURL
    url = f"https://drive.google.com/uc?id={file_id}"
    
    print(f"📥 ダウンロード開始: {destination}")
    print(f"   URL: {url}")
    
    try:
        # ストリーミングダウンロード
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        # ファイルサイズを取得
        total_size = int(response.headers.get('content-length', 0))
        block_size = 8192  # 8KB
        downloaded = 0
        
        # ファイルに書き込み
        with open(destination, 'wb') as f:
            for chunk in response.iter_content(chunk_size=block_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    
                    # 進捗表示
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"\r   進捗: {percent:.1f}% ({downloaded}/{total_size} bytes)", end='')
        
        print(f"\n✓ ダウンロード完了: {destination}")
        return True
        
    except Exception as e:
        print(f"\n✗ ダウンロード失敗: {e}")
        return False


def main():
    """メイン処理"""
    # osnet_x1_0_msmt17.ptのGoogle Drive ID
    file_id = "1IosIFlLiulGIjwW3H8uMRmx3MzPwf86x"
    
    # 保存先（プロジェクトのルートディレクトリ）
    script_dir = Path(__file__).parent
    destination = script_dir / "osnet_x1_0_msmt17.pt"
    
    # すでにファイルが存在する場合はスキップ
    if destination.exists():
        print(f"⚠️  ファイルは既に存在します: {destination}")
        print(f"   サイズ: {destination.stat().st_size} bytes")
        
        # 上書きするか確認
        response = input("   上書きダウンロードしますか？ (y/N): ")
        if response.lower() != 'y':
            print("キャンセルしました。")
            return
    
    # ダウンロード実行
    success = download_file_from_google_drive(file_id, str(destination))
    
    if success:
        # ファイルサイズを確認
        file_size = destination.stat().st_size
        print(f"\n✓ ファイル情報:")
        print(f"   パス: {destination}")
        print(f"   サイズ: {file_size:,} bytes ({file_size / (1024*1024):.2f} MB)")
        
        # 次のステップを案内
        print(f"\n📝 次のステップ:")
        print(f"   1. custom_tracker.yaml を開く")
        print(f"   2. 'model: auto' を 'model: osnet_x1_0_msmt17.pt' に変更")
        print(f"   3. アプリを再起動して動作確認")
    else:
        print("\n⚠️  ダウンロードに失敗しました。")
        print("   手動でダウンロードする場合:")
        print(f"   URL: https://drive.google.com/uc?id={file_id}")
        print(f"   保存先: {destination}")
        sys.exit(1)


if __name__ == "__main__":
    main()
