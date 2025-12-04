"""
動画可視化モジュール
トラッキング結果を動画にオーバーレイ描画
"""

import cv2
import yaml
import subprocess
import os
from typing import Dict, List, Tuple, Optional
from pathlib import Path


class VideoVisualizer:
    """動画にトラッキング結果を描画するクラス"""

    def __init__(self, config_path: str = "config.yaml"):
        """
        初期化

        Args:
            config_path: 設定ファイルのパス
        """
        # 設定読み込み
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.vis_config = self.config['visualization']
        self.output_config = self.config['output']

    def create_annotated_video(
        self,
        input_video_path: str,
        tracking_results: List[Dict],
        tracking_data: Dict,
        roi_config: dict,
        output_path: str,
        progress_callback: Optional[callable] = None,
        zone_ids: Optional[set] = None
    ) -> str:
        """
        解析結果を動画にオーバーレイして出力（2ROI対応）

        Args:
            input_video_path: 入力動画のパス
            tracking_results: トラッキング結果
            tracking_data: ROI解析結果
            roi_config: ROI設定 {'mode': 'single'|'dual', 'measurement_zone': dict, 'shelf_roi': dict}
            output_path: 出力動画のパス
            progress_callback: 進捗コールバック関数
            zone_ids: 測定ゾーン内IDセット（dual mode時のみ）。Noneの場合は全ID表示

        Returns:
            出力動画のパス
        """
        mode = roi_config.get('mode', 'single')
        measurement_zone = roi_config.get('measurement_zone')
        shelf_roi = roi_config.get('shelf_roi', roi_config.get('roi'))

        # 後方互換性: 旧形式の単一roi指定を許容
        if shelf_roi is None and 'roi' not in roi_config:
            shelf_roi = roi_config
            mode = 'single'
        # 入力動画を開く
        cap = cv2.VideoCapture(input_video_path)

        if not cap.isOpened():
            raise ValueError(f"動画ファイルを開けませんでした: {input_video_path}")

        # 動画情報取得
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 出力動画の設定
        fourcc = cv2.VideoWriter_fourcc(*self.output_config['video_codec'])
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        print(f"動画生成開始: {output_path}")

        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                break

            # 現在フレームのトラッキング結果を取得
            if frame_idx < len(tracking_results):
                frame_result = tracking_results[frame_idx]

                # ROI枠を描画
                if mode == 'dual':
                    frame = self._draw_measurement_zone(frame, measurement_zone)
                frame = self._draw_shelf_roi(frame, shelf_roi)

                # 各検出結果を描画
                for detection in frame_result['detections']:
                    track_id = detection['track_id']

                    if track_id < 0:
                        continue

                    # 【重要】dual modeかつzone_idsが指定されている場合、ゾーン内IDのみ描画
                    if mode == 'dual' and zone_ids is not None:
                        if track_id not in zone_ids:
                            continue  # ゾーン外IDはスキップ

                    bbox = detection['bbox']

                    # 3色判定（dual mode）
                    if mode == 'dual':
                        in_zone = self._is_inside_zone(bbox, measurement_zone)
                        in_shelf = self._is_inside_roi_shelf(bbox, shelf_roi)

                        # 【修正】赤い人もbboxとIDを表示する
                        if in_shelf:
                            color_type = 'shelf'   # 赤：棚内（IDも表示）
                        elif in_zone:
                            color_type = 'zone'    # オレンジ：ゾーン内（IDも表示）
                        else:
                            # 緑：ゾーン外（zone_idsでスキップ済みだが念のため）
                            continue
                    else:
                        # シングルモード（既存ロジック維持）
                        in_shelf = self._is_inside_roi_shelf(bbox, shelf_roi)
                        color_type = 'shelf' if in_shelf else 'outside'

                    # バウンディングボックスとIDを描画（オレンジのみ到達）
                    frame = self._draw_detection(
                        frame, bbox, track_id, color_type
                    )

            # フレームを出力
            out.write(frame)

            # 進捗コールバック
            if progress_callback:
                progress_callback(frame_idx + 1, total_frames)

            frame_idx += 1

        cap.release()
        out.release()

        print(f"✓ 動画生成完了: {frame_idx}フレーム")
        
        # H.264形式に変換(Streamlit互換性のため)
        h264_output_path = output_path.replace('.mp4', '_h264.mp4')
        converted = self._convert_to_h264(output_path, h264_output_path)
        
        if converted:
            print(f"✓ H.264変換完了: {h264_output_path}")
            # 元のファイルを削除して、H.264版をリネーム
            try:
                os.remove(output_path)
                os.rename(h264_output_path, output_path)
            except Exception as e:
                print(f"⚠️ ファイル置換エラー: {e}")
        else:
            print("⚠️ H.264変換失敗 - 元のファイルを使用")

        return output_path

    def _draw_measurement_zone(self, frame, zone_roi: Dict[str, int]):
        """
        測定ゾーンを黄色破線で描画

        Args:
            frame: 入力フレーム
            zone_roi: 測定ゾーン座標

        Returns:
            描画済みフレーム
        """
        x1, y1 = zone_roi['x1'], zone_roi['y1']
        x2, y2 = zone_roi['x2'], zone_roi['y2']

        color = (0, 255, 255)  # 黄色（BGR）
        thickness = 3

        # 破線描画（セグメント方式）
        dash_length = 20
        gap_length = 10

        # 上辺
        for x in range(x1, x2, dash_length + gap_length):
            cv2.line(frame, (x, y1), (min(x + dash_length, x2), y1), color, thickness)

        # 下辺
        for x in range(x1, x2, dash_length + gap_length):
            cv2.line(frame, (x, y2), (min(x + dash_length, x2), y2), color, thickness)

        # 左辺
        for y in range(y1, y2, dash_length + gap_length):
            cv2.line(frame, (x1, y), (x1, min(y + dash_length, y2)), color, thickness)

        # 右辺
        for y in range(y1, y2, dash_length + gap_length):
            cv2.line(frame, (x2, y), (x2, min(y + dash_length, y2)), color, thickness)

        # ラベル
        cv2.putText(frame, "Measurement Zone", (x1 + 10, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        return frame

    def _draw_shelf_roi(self, frame, shelf_roi: Dict[str, int]):
        """
        対象棚ROIを赤色実線で描画

        Args:
            frame: 入力フレーム
            shelf_roi: 対象棚ROI座標

        Returns:
            描画済みフレーム
        """
        x1, y1 = shelf_roi['x1'], shelf_roi['y1']
        x2, y2 = shelf_roi['x2'], shelf_roi['y2']

        color = (0, 0, 255)  # 赤色（BGR）
        thickness = 3

        # 実線矩形
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # ラベル
        cv2.putText(frame, "Target Shelf ROI", (x1 + 10, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        return frame

    def _draw_detection(
        self,
        frame,
        bbox: Dict[str, float],
        track_id: int,
        color_type: str
    ):
        """
        検出結果（BBox + ID）を描画（3色対応）

        Args:
            frame: 入力フレーム
            bbox: バウンディングボックス座標
            track_id: トラッキングID
            color_type: 'shelf' | 'zone' | 'outside'

        Returns:
            描画済みフレーム
        """
        x1, y1 = int(bbox['x1']), int(bbox['y1'])
        x2, y2 = int(bbox['x2']), int(bbox['y2'])

        # 色の選択（3色対応）
        if color_type == 'shelf':
            color = tuple(self.vis_config['bbox_color_inside'])  # 赤
        elif color_type == 'zone':
            color = (0, 165, 255)  # オレンジ (BGR)
        else:  # 'outside'
            color = tuple(self.vis_config['bbox_color_outside'])  # 緑

        thickness = self.vis_config['bbox_thickness']

        # バウンディングボックス描画
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # ID番号を描画（ボックス上部）
        label = f"ID:{track_id}"
        label_size, _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            self.vis_config['font_scale'],
            self.vis_config['font_thickness']
        )

        # ラベル背景
        cv2.rectangle(
            frame,
            (x1, y1 - label_size[1] - 10),
            (x1 + label_size[0], y1),
            color,
            -1  # 塗りつぶし
        )

        # ラベルテキスト
        cv2.putText(
            frame,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.vis_config['font_scale'],
            (255, 255, 255),  # 白
            self.vis_config['font_thickness']
        )

        return frame

    def _is_inside_zone(self, bbox: Dict[str, float], zone_roi: Dict[str, int]) -> bool:
        """
        バウンディングボックス全体が測定ゾーンと交差しているか判定
        （analyzer.pyのis_inside_zoneと同じロジック）

        Args:
            bbox: バウンディングボックス
            zone_roi: 測定ゾーン座標

        Returns:
            ゾーン内ならTrue
        """
        if zone_roi is None:
            return True

        # BBox全体とZoneの矩形交差判定
        x_overlap = max(0, min(zone_roi['x2'], bbox['x2']) - max(zone_roi['x1'], bbox['x1']))
        y_overlap = max(0, min(zone_roi['y2'], bbox['y2']) - max(zone_roi['y1'], bbox['y1']))

        return (x_overlap * y_overlap) > 0

    def _is_inside_roi_shelf(self, bbox: Dict[str, float], shelf_roi: Dict[str, int]) -> bool:
        """
        バウンディングボックス全体が対象棚ROIと交差しているか判定
        （analyzer.pyのis_inside_roiと同じロジック）

        Args:
            bbox: バウンディングボックス
            shelf_roi: 対象棚ROI座標

        Returns:
            ROI内ならTrue
        """
        # BBox全体とShelf ROIの矩形交差判定
        x_overlap = max(0, min(shelf_roi['x2'], bbox['x2']) - max(shelf_roi['x1'], bbox['x1']))
        y_overlap = max(0, min(shelf_roi['y2'], bbox['y2']) - max(shelf_roi['y1'], bbox['y1']))

        return (x_overlap * y_overlap) > 0

    def draw_roi_on_frame(self, frame, roi_config: dict):
        """
        単一フレームにROIを描画（プレビュー用、2ROI対応）

        Args:
            frame: 入力フレーム
            roi_config: ROI設定 {'mode': 'single'|'dual', 'measurement_zone': dict, 'shelf_roi': dict}

        Returns:
            描画済みフレーム
        """
        frame = frame.copy()
        mode = roi_config.get('mode', 'single')
        measurement_zone = roi_config.get('measurement_zone')
        shelf_roi = roi_config.get('shelf_roi', roi_config.get('roi'))

        # 後方互換性
        if shelf_roi is None and 'roi' not in roi_config:
            shelf_roi = roi_config
            mode = 'single'

        if mode == 'dual':
            frame = self._draw_measurement_zone(frame, measurement_zone)
        frame = self._draw_shelf_roi(frame, shelf_roi)

        return frame

    def _convert_to_h264(self, input_path: str, output_path: str) -> bool:
        """
        動画をH.264形式に変換(ffmpeg使用)

        Args:
            input_path: 入力動画のパス
            output_path: 出力動画のパス

        Returns:
            変換成功ならTrue
        """
        try:
            # ffmpegコマンドを実行
            cmd = [
                'ffmpeg',
                '-i', input_path,
                '-c:v', 'libx264',  # H.264コーデック
                '-preset', 'medium',  # エンコード速度
                '-crf', '23',  # 品質(0-51, 低いほど高品質)
                '-c:a', 'aac',  # 音声コーデック
                '-b:a', '128k',  # 音声ビットレート
                '-movflags', '+faststart',  # ウェブ再生最適化
                '-y',  # 上書き
                output_path
            ]
            
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=300  # 5分タイムアウト
            )
            
            return result.returncode == 0
            
        except FileNotFoundError:
            print("⚠️ ffmpegが見つかりません。インストールしてください。")
            return False
        except subprocess.TimeoutExpired:
            print("⚠️ ffmpeg変換がタイムアウトしました。")
            return False
        except Exception as e:
            print(f"⚠️ H.264変換エラー: {e}")
            return False

