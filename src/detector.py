"""
人物検出・トラッキングモジュール
YOLOv8による検出 + BoxMOT DeepOcSortによるトラッキング
"""

import cv2
import yaml
import torch
from pathlib import Path
from ultralytics import YOLO
from boxmot import DeepOcSort
from typing import Dict, List, Tuple, Optional
import numpy as np


class PersonDetector:
    """YOLOv8 + BoxMOT DeepOcSortによる人物検出・トラッキングクラス"""

    def __init__(self, config_path: str = "config.yaml"):
        """
        初期化

        Args:
            config_path: 設定ファイルのパス
        """
        # 設定読み込み
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.yolo_config = self.config['yolo']
        self.boxmot_config = self.config.get('boxmot', {})

        # YOLOv8モデルのロード（検出のみ）
        self.model = YOLO(self.yolo_config['model'])

        # GPU/CPU設定
        self.device = 'cuda:0' if torch.cuda.is_available() and self.yolo_config.get('device', 0) == 0 else 'cpu'

        # BoxMOT DeepOcSortトラッカーの初期化（初回）
        self.tracker = self._init_tracker()

        # ID再割り当て用
        self.id_map = {}
        self.next_id = 1

        print(f"✓ YOLOv8モデルロード完了: {self.yolo_config['model']}")
        print(f"✓ デバイス: {self.device}")
        print(f"✓ BoxMOT DeepOcSort初期化完了")
        print(f"  - ReIDモデル: {self.boxmot_config.get('reid_model', 'osnet_x0_25_msmt17.pt')}")
        print(f"  - max_age: {self.tracker.max_age}")
        print(f"  - iou_threshold: {self.tracker.iou_threshold}")

    def _init_tracker(self):
        """BoxMOT DeepOcSortトラッカーの初期化"""
        device_obj = torch.device(self.device)
        return DeepOcSort(
            reid_weights=Path(self.boxmot_config.get('reid_model', 'osnet_x0_25_msmt17.pt')),
            device=device_obj,
            half=self.boxmot_config.get('fp16', True),
            per_class=False,
            max_age=self.boxmot_config.get('track_buffer', 90),
            iou_threshold=self.boxmot_config.get('match_thresh', 0.6),
        )

    def detect_and_track(
        self,
        video_path: str,
        progress_callback: Optional[callable] = None
    ) -> Tuple[List[Dict], int, Tuple[int, int]]:
        """
        動画から人物を検出・トラッキング

        Args:
            video_path: 入力動画のパス
            progress_callback: 進捗コールバック関数 (現在フレーム, 総フレーム数)

        Returns:
            - トラッキング結果のリスト (各フレームの検出情報)
            - 総フレーム数
            - 動画の解像度 (width, height)
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"動画ファイルを開けませんでした: {video_path}")

        # 動画情報取得
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"動画情報: {width}x{height}, {fps}fps, {total_frames}フレーム")

        tracking_results = []
        frame_idx = 0

        # トラッカー初期化（動画ごとに新規作成）
        self.tracker = self._init_tracker()
        self.id_map = {}
        self.next_id = 1

        # トラックキャッシュ（ID表示継続用）
        last_valid_tracks = np.empty((0, 8))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_data = {
                'frame_idx': frame_idx,
                'timestamp': frame_idx / fps if fps > 0 else 0,
                'detections': []
            }

            # YOLO検出のみ実行
            detections = self.model(
                frame,
                classes=self.yolo_config['classes'],  # person only
                conf=self.yolo_config['confidence'],
                iou=self.yolo_config['iou'],
                imgsz=self.yolo_config.get('imgsz', 640),  # 推論画像サイズ (デフォルト640)
                verbose=False
            )[0]

            # BoxMOTトラッキング（エラーハンドリング付き）
            if len(detections.boxes) > 0:
                # 検出あり → BoxMOT実行
                dets = detections.boxes.data.cpu().numpy()
                try:
                    tracks = self.tracker.update(dets, frame)
                    if tracks.shape[0] > 0:
                        last_valid_tracks = tracks.copy()  # 有効なトラックをキャッシュ
                except (IndexError, Exception) as e:
                    # BoxMOT内部エラー時はキャッシュを使用
                    print(f"⚠️ トラッキングエラー (キャッシュ使用): {e}")
                    tracks = last_valid_tracks
            else:
                # 検出なし → キャッシュを使用（空配列をBoxMOTに渡さない）
                tracks = last_valid_tracks

            # tracking_resultsに変換（キャッシュされたトラックも含めて常に処理）
            for track in tracks:
                x1, y1, x2, y2, track_id, conf, cls_id, _ = track

                # ID renumbering（連番化）
                raw_id = int(track_id)
                if raw_id not in self.id_map:
                    self.id_map[raw_id] = self.next_id
                    self.next_id += 1
                display_id = self.id_map[raw_id]

                detection = {
                    'track_id': display_id,
                    'bbox': {
                        'x1': float(x1),
                        'y1': float(y1),
                        'x2': float(x2),
                        'y2': float(y2)
                    },
                    'confidence': float(conf),
                    # 足元座標（中央下部）
                    'foot_position': {
                        'x': float((x1 + x2) / 2),
                        'y': float(y2)
                    }
                }

                frame_data['detections'].append(detection)

            tracking_results.append(frame_data)

            # 進捗コールバック
            if progress_callback:
                progress_callback(frame_idx + 1, total_frames)

            frame_idx += 1

        cap.release()

        print(f"✓ トラッキング完了: {frame_idx}フレーム処理")

        # === Phase E: 短命IDフィルタリング（誤検出除外） ===
        # 1. 各IDの初出・最終出現フレームを記録
        id_frames = {}
        for frame_data in tracking_results:
            frame_idx_data = frame_data['frame_idx']
            for detection in frame_data['detections']:
                track_id = detection['track_id']
                if track_id not in id_frames:
                    id_frames[track_id] = {'first': frame_idx_data, 'last': frame_idx_data}
                else:
                    id_frames[track_id]['last'] = frame_idx_data

        # 2. 短命ID（5秒未満）を特定
        min_frames = int(fps * 5.0)  # 5秒 = fps * 5 フレーム
        short_lived_ids = set()
        for track_id, frames in id_frames.items():
            duration = frames['last'] - frames['first'] + 1
            if duration < min_frames:
                short_lived_ids.add(track_id)

        if short_lived_ids:
            print(f"⚠️ 短命ID除外: {len(short_lived_ids)}個のIDを除外 (閾値: {min_frames}フレーム, 5.0秒)")

        # 3. tracking_resultsから短命IDを除外
        filtered_results = []
        for frame_data in tracking_results:
            filtered_detections = [
                det for det in frame_data['detections']
                if det['track_id'] not in short_lived_ids
            ]
            filtered_results.append({
                'frame_idx': frame_data['frame_idx'],
                'timestamp': frame_data['timestamp'],
                'detections': filtered_detections
            })

        # 4. 残存IDを連番に再採番（歯抜けを防ぐ）
        remaining_ids = set()
        for frame_data in filtered_results:
            for detection in frame_data['detections']:
                remaining_ids.add(detection['track_id'])

        id_renumber_map = {}
        new_id = 1
        for old_id in sorted(remaining_ids):
            id_renumber_map[old_id] = new_id
            new_id += 1

        # tracking_resultsのIDを再採番
        for frame_data in filtered_results:
            for detection in frame_data['detections']:
                detection['track_id'] = id_renumber_map[detection['track_id']]

        tracking_results = filtered_results
        # === Phase E完了 ===

        print(f"✓ 検出された総人数（ユニークID）: {len(remaining_ids)}")

        return tracking_results, total_frames, (width, height)

    def get_video_info(self, video_path: str) -> Dict:
        """
        動画の基本情報を取得

        Args:
            video_path: 動画ファイルのパス

        Returns:
            動画情報の辞書
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"動画ファイルを開けませんでした: {video_path}")

        info = {
            'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
        }

        cap.release()

        return info

    def get_first_frame(self, video_path: str) -> np.ndarray:
        """
        動画の最初のフレームを取得（プレビュー用）

        Args:
            video_path: 動画ファイルのパス

        Returns:
            最初のフレーム画像（numpy array）
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"動画ファイルを開けませんでした: {video_path}")

        ret, frame = cap.read()
        cap.release()

        if not ret:
            raise ValueError("最初のフレームの読み込みに失敗しました")

        return frame
