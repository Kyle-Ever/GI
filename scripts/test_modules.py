"""
モジュール単体テスト
各モジュールの基本機能を検証
"""

import sys
import os
import yaml
import pandas as pd
import numpy as np

# テスト結果
test_results = {
    'passed': [],
    'failed': []
}

def test_config_yaml():
    """config.yamlの読み込みテスト"""
    try:
        with open('config.yaml', 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        # 必須キーの存在確認
        assert 'yolo' in config, "yolo設定が存在しません"
        assert 'roi' in config, "roi設定が存在しません"
        assert 'output' in config, "output設定が存在しません"
        assert 'visualization' in config, "visualization設定が存在しません"

        test_results['passed'].append('config.yaml読み込み')
        print("✅ config.yaml読み込みテスト: PASSED")
        return True
    except Exception as e:
        test_results['failed'].append(f'config.yaml読み込み: {str(e)}')
        print(f"❌ config.yaml読み込みテスト: FAILED - {str(e)}")
        return False


def test_analyzer_module():
    """analyzer.pyのROI判定ロジックテスト"""
    try:
        from src.analyzer import ROIAnalyzer

        # ROI設定
        roi = {'x1': 100, 'y1': 100, 'x2': 500, 'y2': 500}
        analyzer = ROIAnalyzer(roi)

        # テストケース1: ROI内の座標
        inside_pos = {'x': 300, 'y': 300}
        assert analyzer.is_inside_roi(inside_pos) == True, "ROI内判定が失敗"

        # テストケース2: ROI外の座標
        outside_pos = {'x': 50, 'y': 50}
        assert analyzer.is_inside_roi(outside_pos) == False, "ROI外判定が失敗"

        # テストケース3: 境界値（ROI内）
        boundary_inside = {'x': 100, 'y': 100}
        assert analyzer.is_inside_roi(boundary_inside) == True, "境界値（内側）判定が失敗"

        # テストケース4: 境界値（ROI外）
        boundary_outside = {'x': 501, 'y': 501}
        assert analyzer.is_inside_roi(boundary_outside) == False, "境界値（外側）判定が失敗"

        test_results['passed'].append('ROI判定ロジック')
        print("✅ ROI判定ロジックテスト: PASSED")
        return True
    except Exception as e:
        test_results['failed'].append(f'ROI判定ロジック: {str(e)}')
        print(f"❌ ROI判定ロジックテスト: FAILED - {str(e)}")
        return False


def test_csv_generation():
    """CSV生成機能のテスト"""
    try:
        from src.analyzer import ROIAnalyzer

        roi = {'x1': 100, 'y1': 100, 'x2': 500, 'y2': 500}
        analyzer = ROIAnalyzer(roi)

        # ダミートラッキングデータを設定
        analyzer.tracking_data = {
            1: {'in': 1.5, 'out': 5.2, 'frames': [], 'is_inside': False},
            2: {'in': 3.0, 'out': 8.5, 'frames': [], 'is_inside': False},
            3: {'in': 10.0, 'out': None, 'frames': [], 'is_inside': True}  # まだROI内
        }

        # CSV生成
        df = analyzer.generate_csv_data()

        # 検証
        assert isinstance(df, pd.DataFrame), "DataFrameが生成されていません"
        assert len(df) == 2, "正しく2件のデータが生成されていません（out=Noneは除外）"
        assert 'ID' in df.columns, "IDカラムが存在しません"
        assert 'Enter Time (sec)' in df.columns, "Enter Timeカラムが存在しません"
        assert 'Exit Time (sec)' in df.columns, "Exit Timeカラムが存在しません"
        assert 'Dwell Time (sec)' in df.columns, "Dwell Timeカラムが存在しません"

        # 滞在時間の計算確認
        assert abs(df.iloc[0]['Dwell Time (sec)'] - 3.7) < 0.1, "ID1の滞在時間計算が正しくありません"
        assert abs(df.iloc[1]['Dwell Time (sec)'] - 5.5) < 0.1, "ID2の滞在時間計算が正しくありません"

        test_results['passed'].append('CSV生成機能')
        print("✅ CSV生成機能テスト: PASSED")
        return True
    except Exception as e:
        test_results['failed'].append(f'CSV生成機能: {str(e)}')
        print(f"❌ CSV生成機能テスト: FAILED - {str(e)}")
        return False


def test_utils_module():
    """utils.pyのユーティリティ関数テスト"""
    try:
        from src.utils import validate_roi, format_duration, get_video_duration_str

        # ROI検証テスト
        valid_roi = {'x1': 0, 'y1': 0, 'x2': 100, 'y2': 100}
        assert validate_roi(valid_roi, 200, 200) == True, "有効なROI検証が失敗"

        invalid_roi_1 = {'x1': -10, 'y1': 0, 'x2': 100, 'y2': 100}
        assert validate_roi(invalid_roi_1, 200, 200) == False, "無効なROI（負の値）検証が失敗"

        invalid_roi_2 = {'x1': 0, 'y1': 0, 'x2': 250, 'y2': 100}
        assert validate_roi(invalid_roi_2, 200, 200) == False, "無効なROI（範囲外）検証が失敗"

        invalid_roi_3 = {'x1': 100, 'y1': 100, 'x2': 50, 'y2': 200}
        assert validate_roi(invalid_roi_3, 200, 200) == False, "無効なROI（逆転）検証が失敗"

        # 時間フォーマットテスト
        assert "30.0秒" in format_duration(30.0), "秒フォーマットが正しくありません"
        assert "1分30" in format_duration(90.0), "分フォーマットが正しくありません"

        test_results['passed'].append('ユーティリティ関数')
        print("✅ ユーティリティ関数テスト: PASSED")
        return True
    except Exception as e:
        test_results['failed'].append(f'ユーティリティ関数: {str(e)}')
        print(f"❌ ユーティリティ関数テスト: FAILED - {str(e)}")
        return False


def test_directory_structure():
    """ディレクトリ構造の確認"""
    try:
        required_dirs = ['src', 'storage', 'storage/input', 'storage/output', 'storage/csv']

        for dir_path in required_dirs:
            assert os.path.exists(dir_path), f"ディレクトリが存在しません: {dir_path}"

        test_results['passed'].append('ディレクトリ構造')
        print("✅ ディレクトリ構造テスト: PASSED")
        return True
    except Exception as e:
        test_results['failed'].append(f'ディレクトリ構造: {str(e)}')
        print(f"❌ ディレクトリ構造テスト: FAILED - {str(e)}")
        return False


def test_required_files():
    """必須ファイルの存在確認"""
    try:
        required_files = [
            'config.yaml',
            'requirements.txt',
            'README.md',
            'app.py',
            'src/__init__.py',
            'src/detector.py',
            'src/analyzer.py',
            'src/visualizer.py',
            'src/utils.py'
        ]

        for file_path in required_files:
            assert os.path.exists(file_path), f"ファイルが存在しません: {file_path}"

        test_results['passed'].append('必須ファイル存在確認')
        print("✅ 必須ファイル存在確認テスト: PASSED")
        return True
    except Exception as e:
        test_results['failed'].append(f'必須ファイル存在確認: {str(e)}')
        print(f"❌ 必須ファイル存在確認テスト: FAILED - {str(e)}")
        return False


def run_all_tests():
    """全テストを実行"""
    print("=" * 60)
    print("🧪 棚前消費者行動分析システム - 単体テスト実行")
    print("=" * 60)
    print()

    tests = [
        ("ディレクトリ構造確認", test_directory_structure),
        ("必須ファイル存在確認", test_required_files),
        ("設定ファイル読み込み", test_config_yaml),
        ("ROI判定ロジック", test_analyzer_module),
        ("CSV生成機能", test_csv_generation),
        ("ユーティリティ関数", test_utils_module),
    ]

    for test_name, test_func in tests:
        print(f"\n--- {test_name} ---")
        test_func()

    # 結果サマリー
    print("\n" + "=" * 60)
    print("📊 テスト結果サマリー")
    print("=" * 60)
    print(f"✅ 成功: {len(test_results['passed'])}件")
    print(f"❌ 失敗: {len(test_results['failed'])}件")

    if test_results['passed']:
        print("\n✅ 成功したテスト:")
        for test in test_results['passed']:
            print(f"  - {test}")

    if test_results['failed']:
        print("\n❌ 失敗したテスト:")
        for test in test_results['failed']:
            print(f"  - {test}")

    print("\n" + "=" * 60)

    # 全テスト成功かどうか
    all_passed = len(test_results['failed']) == 0
    if all_passed:
        print("🎉 全てのテストが成功しました！")
    else:
        print("⚠️ 一部のテストが失敗しました。")

    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
