"""
ユーティリティ関数モジュール
CSV保存、ファイル管理などの汎用機能
"""

import os
from pathlib import Path
from datetime import datetime
import pandas as pd
from typing import Dict


def save_csv(df: pd.DataFrame, output_dir: str, filename: str = None) -> str:
    """
    DataFrameをCSVファイルとして保存

    Args:
        df: 保存するDataFrame
        output_dir: 出力ディレクトリ
        filename: ファイル名（Noneの場合はタイムスタンプ付き自動生成）

    Returns:
        保存したファイルのパス
    """
    # 出力ディレクトリの作成
    os.makedirs(output_dir, exist_ok=True)

    # ファイル名生成
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"tracking_data_{timestamp}.csv"

    # 拡張子チェック
    if not filename.endswith('.csv'):
        filename += '.csv'

    filepath = os.path.join(output_dir, filename)

    # CSV保存
    df.to_csv(filepath, index=False, encoding='utf-8-sig')  # Excel対応のためBOM付き

    print(f"✓ CSV保存完了: {filepath}")

    return filepath


def get_unique_filename(directory: str, base_name: str, extension: str) -> str:
    """
    ユニークなファイル名を生成（既存ファイルとの重複回避）

    Args:
        directory: 保存先ディレクトリ
        base_name: ベースファイル名
        extension: 拡張子（ドット含む、例: '.mp4'）

    Returns:
        ユニークなファイル名
    """
    # タイムスタンプを追加
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{base_name}_{timestamp}{extension}"

    filepath = os.path.join(directory, filename)

    # 万が一重複する場合は連番を追加
    counter = 1
    while os.path.exists(filepath):
        filename = f"{base_name}_{timestamp}_{counter}{extension}"
        filepath = os.path.join(directory, filename)
        counter += 1

    return filename


def ensure_directory(directory: str) -> None:
    """
    ディレクトリが存在しない場合は作成

    Args:
        directory: ディレクトリパス
    """
    os.makedirs(directory, exist_ok=True)


def format_duration(seconds: float) -> str:
    """
    秒数を読みやすい形式にフォーマット

    Args:
        seconds: 秒数

    Returns:
        フォーマットされた文字列（例: "1分30秒"）
    """
    if seconds < 60:
        return f"{seconds:.1f}秒"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}分{secs:.1f}秒"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}時間{minutes}分{secs:.1f}秒"


def validate_roi(roi: Dict[str, int], video_width: int, video_height: int) -> bool:
    """
    ROI座標が動画サイズ内に収まっているか検証

    Args:
        roi: ROI座標
        video_width: 動画の幅
        video_height: 動画の高さ

    Returns:
        有効ならTrue
    """
    if roi['x1'] < 0 or roi['x2'] > video_width:
        return False
    if roi['y1'] < 0 or roi['y2'] > video_height:
        return False
    if roi['x1'] >= roi['x2'] or roi['y1'] >= roi['y2']:
        return False

    return True


def get_video_duration_str(total_frames: int, fps: float) -> str:
    """
    動画の長さを読みやすい形式で取得

    Args:
        total_frames: 総フレーム数
        fps: フレームレート

    Returns:
        フォーマットされた文字列
    """
    duration_sec = total_frames / fps if fps > 0 else 0
    return format_duration(duration_sec)


def validate_dual_roi(zone_roi: Dict[str, int], shelf_roi: Dict[str, int]) -> bool:
    """
    対象棚ROIが測定ゾーン内に収まっているか検証

    Args:
        zone_roi: 測定ゾーン座標 {'x1': int, 'y1': int, 'x2': int, 'y2': int}
        shelf_roi: 対象棚ROI座標 {'x1': int, 'y1': int, 'x2': int, 'y2': int}

    Returns:
        有効ならTrue

    Raises:
        ValueError: 対象棚ROIが測定ゾーン外にある場合
    """
    if not (shelf_roi['x1'] >= zone_roi['x1'] and
            shelf_roi['y1'] >= zone_roi['y1'] and
            shelf_roi['x2'] <= zone_roi['x2'] and
            shelf_roi['y2'] <= zone_roi['y2']):
        raise ValueError(
            "対象棚ROIは測定ゾーン内に配置してください\n"
            f"測定ゾーン: ({zone_roi['x1']}, {zone_roi['y1']}) - ({zone_roi['x2']}, {zone_roi['y2']})\n"
            f"対象棚ROI: ({shelf_roi['x1']}, {shelf_roi['y1']}) - ({shelf_roi['x2']}, {shelf_roi['y2']})"
        )
    return True
