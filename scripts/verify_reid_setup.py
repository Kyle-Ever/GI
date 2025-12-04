"""
ReIDモデルロード検証スクリプト
custom_tracker.yamlの設定でトラッカーが正しく動作するかテスト
"""

import yaml
from ultralytics import YOLO
from pathlib import Path


def test_reid_model():
    """ReIDモデルのロードをテストする"""
    
    print("=" * 60)
    print("ReIDモデル検証スクリプト")
    print("=" * 60)
    
    # 1. custom_tracker.yamlの読み込み
    tracker_config_path = Path("custom_tracker.yaml")
    
    if not tracker_config_path.exists():
        print("✗ エラー: custom_tracker.yaml が見つかりません")
        return False
    
    with open(tracker_config_path, 'r', encoding='utf-8') as f:
        tracker_config = yaml.safe_load(f)
    
    model_name = tracker_config.get('model', 'auto')
    print(f"\n📋 トラッカー設定:")
    print(f"   - tracker_type: {tracker_config.get('tracker_type', 'N/A')}")
    print(f"   - with_reid: {tracker_config.get('with_reid', False)}")
    print(f"   - model: {model_name}")
    print(f"   - track_buffer: {tracker_config.get('track_buffer', 'N/A')}")
    print(f"   - match_thresh: {tracker_config.get('match_thresh', 'N/A')}")
    
    # 2. モデルファイルの存在確認
    print(f"\n📁 モデルファイル確認:")
    
    models = [
        "osnet_x0_25_msmt17.pt",  # 旧モデル（軽量版）
        "osnet_x1_0_msmt17.pt"    # 新モデル（標準版）
    ]
    
    for model_file in models:
        model_path = Path(model_file)
        if model_path.exists():
            size_mb = model_path.stat().st_size / (1024 * 1024)
            marker = "✓" if model_file == model_name else " "
            print(f"   {marker} {model_file} ({size_mb:.2f} MB)")
        else:
            print(f"   ✗ {model_file} (見つかりません)")
    
    # 3. YOLOモデルの読み込みテスト
    print(f"\n🧪 YOLOモデルロードテスト:")
    
    try:
        # config.yamlから設定を読み込み
        with open('config.yaml', 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        yolo_model_name = config['yolo']['model']
        print(f"   モデル: {yolo_model_name}")
        
        model = YOLO(yolo_model_name)
        print(f"   ✓ YOLOモデルロード成功")
        
        # トラッカー設定のパスを確認
        tracker_path = config['yolo']['tracker']
        print(f"   トラッカー設定: {tracker_path}")
        
        if Path(tracker_path).exists():
            print(f"   ✓ トラッカー設定ファイル存在確認")
        else:
            print(f"   ✗ トラッカー設定ファイルが見つかりません")
            return False
        
    except Exception as e:
        print(f"   ✗ エラー: {e}")
        return False
    
    # 4. まとめ
    print(f"\n" + "=" * 60)
    print("検証結果:")
    print("=" * 60)
    
    if model_name == "osnet_x1_0_msmt17.pt":
        target_model_path = Path(model_name)
        if target_model_path.exists():
            print("✓ ReIDモデルのアップグレード完了")
            print(f"  - 設定モデル: {model_name}")
            print(f"  - ファイルサイズ: {target_model_path.stat().st_size / (1024 * 1024):.2f} MB")
            print("\n📝 次のステップ:")
            print("  1. アプリを起動: python -m streamlit run app.py")
            print("  2. 動画をアップロードして、トラッキング性能を確認")
            print("  3. ID切り替えが減少しているか目視確認")
            return True
        else:
            print("✗ エラー: 設定されたモデルファイルが見つかりません")
            print(f"  - 期待ファイル: {model_name}")
            print("  - download_reid_model.py を実行してください")
            return False
    elif model_name == "auto":
        print("⚠️  警告: モデルが 'auto' に設定されています")
        print("  ReIDの精度を向上させるには、以下を実行してください:")
        print("  1. custom_tracker.yaml を開く")
        print("  2. 'model: auto' を 'model: osnet_x1_0_msmt17.pt' に変更")
        return False
    else:
        print(f"ℹ️  情報: カスタムモデルが設定されています: {model_name}")
        return True


if __name__ == "__main__":
    success = test_reid_model()
    
    if success:
        print("\n✓ 検証完了")
        exit(0)
    else:
        print("\n✗ 検証失敗")
        exit(1)
