"""
ROI判定・滞在時間計測モジュール
指定エリア内での人物の滞在時間を計測
"""

from typing import Dict, List, Tuple, Optional
import pandas as pd


class ROIAnalyzer:
    """ROI（Region of Interest）内での人物行動分析クラス"""

    def __init__(self, roi_config: dict):
        """
        初期化

        Args:
            roi_config: {
                'mode': 'single' | 'dual',
                'measurement_zone': dict (dual時のみ),
                'shelf_roi': dict
            }
        """
        self.roi_config = roi_config
        self.mode = roi_config.get('mode', 'single')
        self.measurement_zone = roi_config.get('measurement_zone')
        self.shelf_roi = roi_config.get('shelf_roi', roi_config.get('roi'))

        # 後方互換性: 旧形式の単一roi指定を許容
        if self.shelf_roi is None and 'roi' not in roi_config:
            self.shelf_roi = roi_config
            self.mode = 'single'

        self.tracking_data = {}  # {track_id: {'zone_in': ts, 'zone_out': ts, 'shelf_in': ts, 'shelf_out': ts, ...}}

    def is_inside_zone(self, bbox: Dict[str, float]) -> bool:
        """
        バウンディングボックス全体が測定ゾーンと交差しているか判定

        Args:
            bbox: バウンディングボックス {'x1': float, 'y1': float, 'x2': float, 'y2': float}

        Returns:
            測定ゾーン内ならTrue（シングルモードは常にTrue）
        """
        if self.measurement_zone is None:
            return True  # シングルモードは常にTrue

        # BBox全体とZoneの矩形交差判定
        x_overlap = max(0, min(self.measurement_zone['x2'], bbox['x2']) - max(self.measurement_zone['x1'], bbox['x1']))
        y_overlap = max(0, min(self.measurement_zone['y2'], bbox['y2']) - max(self.measurement_zone['y1'], bbox['y1']))

        return (x_overlap * y_overlap) > 0

    def is_inside_roi(self, bbox: Dict[str, float]) -> bool:
        """
        バウンディングボックス全体が対象棚ROIと交差しているか判定

        Args:
            bbox: バウンディングボックス {'x1': float, 'y1': float, 'x2': float, 'y2': float}

        Returns:
            ROI内ならTrue
        """
        # BBox全体とShelf ROIの矩形交差判定
        x_overlap = max(0, min(self.shelf_roi['x2'], bbox['x2']) - max(self.shelf_roi['x1'], bbox['x1']))
        y_overlap = max(0, min(self.shelf_roi['y2'], bbox['y2']) - max(self.shelf_roi['y1'], bbox['y1']))

        # 重なり面積が0より大きければ交差している
        return (x_overlap * y_overlap) > 0

    def analyze_tracking_results(self, tracking_results: List[Dict]) -> Dict:
        """
        トラッキング結果を解析（2段階ゾーン対応）

        Args:
            tracking_results: detector.pyからのトラッキング結果

        Returns:
            解析結果の辞書
        """
        # 各フレームの検出結果を処理
        for frame_data in tracking_results:
            timestamp = frame_data['timestamp']
            frame_idx = frame_data['frame_idx']

            for detection in frame_data['detections']:
                track_id = detection['track_id']

                # 無効なID（-1など）はスキップ
                if track_id < 0:
                    continue

                bbox = detection['bbox']
                foot_pos = detection['foot_position']

                # トラッキングデータの初期化
                if track_id not in self.tracking_data:
                    self.tracking_data[track_id] = {
                        'zone_in': None,
                        'zone_out': None,
                        'shelf_in': None,
                        'shelf_out': None,
                        'is_in_zone': False,
                        'is_in_shelf': False,
                        'frames': []
                    }

                data = self.tracking_data[track_id]

                # 【ステップ1】測定ゾーン判定（Dualモードのみ）
                if self.mode == 'dual':
                    currently_in_zone = self.is_inside_zone(bbox)

                    # Zone IN イベント
                    if currently_in_zone and not data['is_in_zone']:
                        data['zone_in'] = timestamp
                        data['is_in_zone'] = True

                    # Zone OUT イベント
                    elif not currently_in_zone and data['is_in_zone']:
                        data['zone_out'] = timestamp
                        data['is_in_zone'] = False

                        # ゾーン退出時、棚内にいる場合は強制OUT
                        if data['is_in_shelf']:
                            data['shelf_out'] = timestamp
                            data['is_in_shelf'] = False

                # 【ステップ2】対象棚ROI判定（ゾーン内IDのみ）
                if self.mode == 'single' or data['is_in_zone']:
                    currently_in_shelf = self.is_inside_roi(bbox)

                    # Shelf IN イベント
                    if currently_in_shelf and not data['is_in_shelf']:
                        data['shelf_in'] = timestamp
                        data['is_in_shelf'] = True

                    # Shelf OUT イベント
                    elif not currently_in_shelf and data['is_in_shelf']:
                        data['shelf_out'] = timestamp
                        data['is_in_shelf'] = False

                # フレーム情報を記録
                data['frames'].append({
                    'frame_idx': frame_idx,
                    'timestamp': timestamp,
                    'is_in_zone': data['is_in_zone'] if self.mode == 'dual' else True,
                    'is_in_shelf': data['is_in_shelf'],
                    'bbox': bbox,
                    'foot_position': foot_pos
                })

        # 最終フレーム処理
        if tracking_results:
            last_timestamp = tracking_results[-1]['timestamp']

            for track_id, data in self.tracking_data.items():
                # ゾーン内に残っている
                if data['is_in_zone'] and data['zone_out'] is None:
                    data['zone_out'] = last_timestamp

                # 棚内に残っている
                if data['is_in_shelf'] and data['shelf_out'] is None:
                    data['shelf_out'] = last_timestamp

        return self.tracking_data

    def generate_csv_data(self) -> pd.DataFrame:
        """
        CSV出力（2段階ゾーン対応）

        Returns:
            pandas DataFrame (シングル/デュアルモードで列が異なる)
        """
        csv_rows = []

        for track_id, data in sorted(self.tracking_data.items()):
            if self.mode == 'single':
                # シングルROIモード（既存ロジック）
                if data.get('shelf_in') is not None and data.get('shelf_out') is not None:
                    csv_rows.append({
                        'ID': track_id,
                        'Enter Time (sec)': round(data['shelf_in'], 2),
                        'Exit Time (sec)': round(data['shelf_out'], 2),
                        'Dwell Time (sec)': round(data['shelf_out'] - data['shelf_in'], 2)
                    })

            elif self.mode == 'dual':
                # デュアルROIモード（測定ゾーンに入ったIDのみ）
                if data['zone_in'] is not None:
                    zone_dwell = (data['zone_out'] or 0) - data['zone_in']

                    shelf_in_str = ''
                    shelf_out_str = ''
                    shelf_dwell = 0.0
                    ratio = 0.0

                    if data['shelf_in'] is not None and data['shelf_out'] is not None:
                        shelf_dwell = data['shelf_out'] - data['shelf_in']
                        shelf_in_str = self._format_timestamp(data['shelf_in'])
                        shelf_out_str = self._format_timestamp(data['shelf_out'])
                        ratio = round(shelf_dwell / zone_dwell, 2) if zone_dwell > 0 else 0.0

                    csv_rows.append({
                        'ID': track_id,
                        'Zone Entry': self._format_timestamp(data['zone_in']),
                        'Zone Exit': self._format_timestamp(data['zone_out']),
                        'Zone Dwell(sec)': round(zone_dwell, 2),
                        'Shelf Entry': shelf_in_str,
                        'Shelf Exit': shelf_out_str,
                        'Shelf Dwell(sec)': round(shelf_dwell, 2),
                        'Zone-to-Shelf Ratio': ratio
                    })

        df = pd.DataFrame(csv_rows)
        return df if not df.empty else pd.DataFrame()

    def _format_timestamp(self, seconds: float) -> str:
        """秒を HH:MM:SS 形式に変換"""
        if seconds is None:
            return ''
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def get_analysis_summary(self) -> Dict:
        """
        解析サマリー（2段階ゾーン対応）

        Returns:
            サマリー情報の辞書
        """
        if self.mode == 'single':
            # 既存ロジック
            total_persons = len(self.tracking_data)
            persons_entered_roi = sum(
                1 for data in self.tracking_data.values()
                if data.get('shelf_in') is not None
            )
            dwell_times = [
                data['shelf_out'] - data['shelf_in']
                for data in self.tracking_data.values()
                if data.get('shelf_in') and data.get('shelf_out')
            ]

        else:  # dual mode
            total_persons = len([d for d in self.tracking_data.values() if d['zone_in']])
            persons_entered_roi = sum(
                1 for data in self.tracking_data.values()
                if data['shelf_in'] is not None
            )
            dwell_times = [
                data['shelf_out'] - data['shelf_in']
                for data in self.tracking_data.values()
                if data['shelf_in'] and data['shelf_out']
            ]

        avg_dwell_time = sum(dwell_times) / len(dwell_times) if dwell_times else 0
        max_dwell_time = max(dwell_times) if dwell_times else 0
        min_dwell_time = min(dwell_times) if dwell_times else 0

        return {
            'total_persons_detected': total_persons,
            'persons_entered_roi': persons_entered_roi,
            'average_dwell_time': round(avg_dwell_time, 2),
            'max_dwell_time': round(max_dwell_time, 2),
            'min_dwell_time': round(min_dwell_time, 2)
        }

    def get_zone_ids(self) -> set:
        """
        測定ゾーンに入ったIDのセットを返す

        Returns:
            ゾーン内IDのセット（dual mode時のみ有効、single modeは空セット）
        """
        if self.mode == 'single':
            return set()  # シングルモードは全ID表示（空セット返却）

        zone_ids = {
            track_id for track_id, data in self.tracking_data.items()
            if data.get('zone_in') is not None
        }
        return zone_ids
