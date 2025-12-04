"""
棚前消費者行動分析システム - MVPバージョン
Streamlit Webアプリケーション（ステージベースUI）
"""

import streamlit as st
import os
import yaml
import cv2
from pathlib import Path
import pandas as pd
import tempfile
from PIL import Image
import numpy as np
from streamlit_drawable_canvas import st_canvas

from src.detector import PersonDetector
from src.analyzer import ROIAnalyzer
from src.visualizer import VideoVisualizer
from src.utils import save_csv, get_unique_filename, ensure_directory, validate_roi, validate_dual_roi


# ページ設定
st.set_page_config(
    page_title="棚前消費者行動分析システム",
    page_icon="src/assets/icons/favicon_vibrant.png",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 設定ファイル読み込み
# @st.cache_resource  # キャッシュを一時的に無効化（YAML更新時のデバッグ用）
def load_config():
    with open('config.yaml', 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

config = load_config()


def load_css():
    """カスタムCSSを読み込む"""
    st.markdown("""
        <style>
        /* メトリクスカードのスタイル */
        div[data-testid="stMetric"] {
            background-color: #f0f2f6;
            border-radius: 10px;
            padding: 15px;
            box-shadow: 2px 2px 5px rgba(0,0,0,0.05);
        }
        
        /* タブのスタイル */
        .stTabs [data-baseweb="tab-list"] {
            gap: 24px;
        }
        .stTabs [data-baseweb="tab"] {
            height: 50px;
            white-space: pre-wrap;
            background-color: #ffffff;
            border-radius: 4px 4px 0px 0px;
            gap: 1px;
            padding-top: 10px;
            padding-bottom: 10px;
        }
        .stTabs [aria-selected="true"] {
            background-color: #e6f3ff;
            border-bottom: 2px solid #0068c9;
        }

        /* --- 新規追加: モダンUI用 --- */
        .hero-title {
            font-size: 3.5rem !important;
            font-weight: 800 !important;
            background: -webkit-linear-gradient(45deg, #0068c9, #da291c);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem !important;
            line-height: 1.2 !important;
        }
        .hero-subtitle {
            font-size: 1.5rem !important;
            color: #6c757d;
            margin-bottom: 2rem !important;
        }
        .step-card {
            background-color: #ffffff;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 12px;
            border-left: 5px solid #0068c9;
            box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        }
        </style>
    """, unsafe_allow_html=True)


# セッションステート初期化
if 'stage' not in st.session_state:
    st.session_state.stage = 1
if 'uploaded_file' not in st.session_state:
    st.session_state.uploaded_file = None
if 'video_path' not in st.session_state:
    st.session_state.video_path = None
if 'video_info' not in st.session_state:
    st.session_state.video_info = None
if 'roi' not in st.session_state:
    st.session_state.roi = None
if 'roi_config' not in st.session_state:
    st.session_state.roi_config = None
if 'measurement_zone' not in st.session_state:
    st.session_state.measurement_zone = None
if 'zone_locked' not in st.session_state:
    st.session_state.zone_locked = False
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None


def reset_session():
    """セッションをリセットして最初に戻る"""
    st.session_state.stage = 1
    st.session_state.uploaded_file = None
    st.session_state.video_path = None
    st.session_state.video_info = None
    st.session_state.roi = None
    st.session_state.roi_config = None
    st.session_state.measurement_zone = None
    st.session_state.zone_locked = False
    st.session_state.analysis_results = None


def stage_1_upload():
    """ステージ1: 動画アップロード (Modern UI)"""
    
    # --- Hero Section ---
    # アイコンとタイトルを中央寄せで配置
    col_spacer_l, col_content, col_spacer_r = st.columns([1, 8, 1])
    with col_content:
        col_hero_icon, col_hero_text = st.columns([1.2, 8])
        with col_hero_icon:
            st.image("src/assets/icons/upload.png", width=120)
        with col_hero_text:
            st.markdown('<p class="hero-title">棚前消費者行動分析システム</p>', unsafe_allow_html=True)
            st.markdown('<p class="hero-subtitle">AIが店舗の映像から「滞在時間」と「関心度」を自動分析します</p>', unsafe_allow_html=True)

    st.markdown("---")

    # --- Main Content (2カラムレイアウト) ---
    col_left, col_right = st.columns([5, 4], gap="large")

    with col_left:
        st.subheader("📤 動画をアップロード")
        
        # ファイルアップローダー
        uploaded_file = st.file_uploader(
            "解析対象の動画ファイルを選択",
            type=['mp4', 'avi', 'mov'],
            help="MP4, AVI, MOV形式の動画ファイルに対応しています（最大500MB）"
        )

        if uploaded_file is None:
             st.info("💡 **対応フォーマット**: MP4, AVI, MOV (推奨: 300MB以下)")

    with col_right:
        if uploaded_file is None:
            # 未アップロード時はガイドを表示
            st.subheader("🚀 3ステップで簡単解析")
            st.markdown("""
            <div class="step-card">
                <b>1. 動画をアップロード</b><br>
                <small style="color: #666;">店舗の防犯カメラ映像などをドラッグ＆ドロップ。</small>
            </div>
            <div class="step-card">
                <b>2. エリアを設定</b><br>
                <small style="color: #666;">画面上で分析したい棚の範囲を指定します。</small>
            </div>
            <div class="step-card">
                <b>3. 自動レポート生成</b><br>
                <small style="color: #666;">AIが滞在時間を計測し、グラフと動画で可視化します。</small>
            </div>
            """, unsafe_allow_html=True)

    # --- 動画処理ロジック ---
    if uploaded_file is not None:
        # 一時ファイルとして保存
        temp_dir = tempfile.mkdtemp()
        input_video_path = os.path.join(temp_dir, uploaded_file.name)

        with open(input_video_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with col_left:
            st.success(f"✅ アップロード完了: {uploaded_file.name}")

            # 大容量ファイル警告
            file_size_mb = uploaded_file.size / (1024 * 1024)
            if file_size_mb > 300:
                st.warning(f"⚠️ **大容量動画**: {file_size_mb:.1f} MB (処理に時間がかかります)")

        # 動画情報取得
        try:
            detector = PersonDetector()
            video_info = detector.get_video_info(input_video_path)

            # 右カラムに動画情報を表示
            with col_right:
                st.subheader("📹 動画情報")
                st.markdown(f"""
                <div class="step-card" style="border-left: 5px solid #28a745;">
                    <b>解像度</b>: {video_info['width']}x{video_info['height']}<br>
                    <b>FPS</b>: {video_info['fps']:.1f}<br>
                    <b>長さ</b>: {video_info['duration']:.1f}秒
                </div>
                """, unsafe_allow_html=True)
                
                # 次へボタン
                if st.button("➡️ 次へ: ROI設定", type="primary", use_container_width=True):
                    st.session_state.uploaded_file = uploaded_file
                    st.session_state.video_path = input_video_path
                    st.session_state.video_info = video_info
                    st.session_state.stage = 2
                    st.rerun()

        except Exception as e:
            st.error(f"❌ 動画読み込みエラー: {str(e)}")


def stage_2_roi():
    """ステージ2: ROI設定（2段階方式）"""
    col1, col2 = st.columns([0.5, 7], gap="small")
    with col1:
        st.image("src/assets/icons/roi.png", width=100)
    with col2:
        st.title("棚前消費者行動分析システム")
        st.markdown("### ステージ 2/3: ROI設定")
    st.markdown("---")

    # デフォルトROI
    default_zone = config['roi']['measurement_zone']
    default_shelf = config['roi']['shelf_roi']

    try:
        detector = PersonDetector()
        first_frame = detector.get_first_frame(st.session_state.video_path)

        # BGR -> RGB
        first_frame_rgb = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(first_frame_rgb)
        orig_width, orig_height = pil_image.size

        # Canvas表示サイズを調整
        display_width = 1200
        scale = min(1.0, display_width / orig_width)
        display_height = int(orig_height * scale)
        display_width = int(orig_width * scale)

        # 【Step 1: 測定ゾーン設定】
        if not st.session_state.zone_locked:
            st.info("📐 **Step 1/2**: まず測定ゾーン（人物を検出・追跡するエリア）を設定してください")

            zone_canvas = st_canvas(
                fill_color="rgba(255, 255, 0, 0.2)",
                stroke_width=3,
                stroke_color="#FFFF00",
                background_image=pil_image,
                update_streamlit=True,
                height=display_height,
                width=display_width,
                drawing_mode="rect",
                key="zone_canvas",
            )

            measurement_zone = extract_roi_from_canvas(zone_canvas, scale, default_zone)
            st.success(f"測定ゾーン座標: ({measurement_zone['x1']}, {measurement_zone['y1']}) - ({measurement_zone['x2']}, {measurement_zone['y2']})")

            if st.button("✅ 測定ゾーンを確定", type="primary", use_container_width=True):
                st.session_state.measurement_zone = measurement_zone
                st.session_state.zone_locked = True
                st.rerun()

        # 【Step 2: 対象棚ROI設定】
        else:
            st.success("✅ 測定ゾーン確定")
            st.info("🎯 **Step 2/2**: 次に対象棚ROI（滞在時間を測定する棚エリア）を測定ゾーン内に設定してください")

            # ロック済み測定ゾーンをオーバーレイ表示
            initial_objects = [create_zone_overlay(st.session_state.measurement_zone, scale)]

            shelf_canvas = st_canvas(
                fill_color="rgba(255, 0, 0, 0.2)",
                stroke_width=3,
                stroke_color="#FF0000",
                background_image=pil_image,
                initial_drawing={"objects": initial_objects},
                update_streamlit=True,
                height=display_height,
                width=display_width,
                drawing_mode="rect",
                key="shelf_canvas",
            )

            shelf_roi = extract_roi_from_canvas(shelf_canvas, scale, default_shelf)

            # バリデーション
            try:
                validate_dual_roi(st.session_state.measurement_zone, shelf_roi)
                st.success(f"✅ 対象棚ROI座標: ({shelf_roi['x1']}, {shelf_roi['y1']}) - ({shelf_roi['x2']}, {shelf_roi['y2']})")

                # ROI config保存
                st.session_state.roi_config = {
                    'mode': 'dual',
                    'measurement_zone': st.session_state.measurement_zone,
                    'shelf_roi': shelf_roi
                }
                st.session_state.roi = shelf_roi  # 後方互換性

                # ROIプレビュー
                st.markdown("### ROIプレビュー")
                visualizer = VideoVisualizer()
                preview_frame = visualizer.draw_roi_on_frame(first_frame, st.session_state.roi_config)

                preview_frame = cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB)
                st.image(preview_frame, caption="測定ゾーン（黄色破線）+ 対象棚ROI（赤色実線）", use_container_width=True)

                # ナビゲーションボタン
                st.markdown("---")
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("⬅️ 戻る: 測定ゾーン再設定", use_container_width=True):
                        st.session_state.zone_locked = False
                        st.rerun()
                with col2:
                    if st.button("➡️ 次へ: 解析開始", type="primary", use_container_width=True):
                        st.session_state.stage = 3
                        st.rerun()

            except ValueError as e:
                st.error(f"❌ {e}")
                if st.button("⬅️ 測定ゾーン再設定", use_container_width=True):
                    st.session_state.zone_locked = False
                    st.rerun()

        # 最初のステージに戻るボタン
        if not st.session_state.zone_locked:
            st.markdown("---")
            if st.button("⬅️ 戻る: 動画アップロード", use_container_width=True):
                st.session_state.stage = 1
                st.session_state.zone_locked = False
                st.rerun()

    except Exception as e:
        st.error(f"❌ プレビュー読み込みエラー: {e}")


def stage_3_analysis():
    """ステージ3: 解析実行と結果表示"""
    """ステージ3: 解析実行と結果表示"""
    col1, col2 = st.columns([0.5, 7], gap="small")
    with col1:
        st.image("src/assets/icons/analytics.png", width=100)
    with col2:
        st.title("棚前消費者行動分析システム")
        st.markdown("### ステージ 3/3: 解析結果")
    st.markdown("---")

    # 解析が未実行の場合、解析を実行
    if st.session_state.analysis_results is None:
        st.subheader("解析実行中...")

        try:
            # プログレスバー
            progress_text = st.empty()
            progress_bar = st.progress(0)

            # ステップ1: トラッキング
            progress_text.text("ステップ 1/3: 人物検出・トラッキング中...")

            def tracking_progress(current, total):
                progress_bar.progress(int((current / total) * 33))

            detector = PersonDetector()
            tracking_results, total_frames, (width, height) = detector.detect_and_track(
                st.session_state.video_path,
                progress_callback=tracking_progress
            )

            st.success(f"✅ トラッキング完了: {len(tracking_results)}フレーム処理")

            # ROI config取得（後方互換性考慮）
            roi_config = st.session_state.get('roi_config')
            if roi_config is None:
                # 旧形式（シングルROI）
                roi_config = {
                    'mode': 'single',
                    'measurement_zone': None,
                    'shelf_roi': st.session_state.roi
                }

            # デバッグ: 検出数を確認
            total_detections = sum(len(frame['detections']) for frame in tracking_results)
            if roi_config['mode'] == 'dual':
                st.info(f"🔍 デバッグ: 総検出数={total_detections}, モード=デュアルROI")
            else:
                st.info(f"🔍 デバッグ: 総検出数={total_detections}, モード=シングルROI")

            # ステップ2: ROI解析
            progress_text.text("ステップ 2/3: ROI解析・滞在時間計測中...")
            progress_bar.progress(40)

            analyzer = ROIAnalyzer(roi_config)
            tracking_data = analyzer.analyze_tracking_results(tracking_results)

            # ゾーン内IDセットを取得（dual mode時のみ）
            zone_ids = analyzer.get_zone_ids() if roi_config.get('mode') == 'dual' else None

            # CSV生成
            df = analyzer.generate_csv_data()

            st.success(f"✅ 解析完了: {len(df)}件の滞在記録を検出")

            # ステップ3: 動画生成
            progress_text.text("ステップ 3/3: 解析済み動画生成中...")

            def video_progress(current, total):
                progress_bar.progress(40 + int((current / total) * 60))

            # 出力パス生成
            ensure_directory(config['output']['video_dir'])
            output_filename = get_unique_filename(
                config['output']['video_dir'],
                "analyzed",
                config['output']['video_extension']
            )
            output_video_path = os.path.join(
                config['output']['video_dir'],
                output_filename
            )

            visualizer = VideoVisualizer()
            visualizer.create_annotated_video(
                st.session_state.video_path,
                tracking_results,
                tracking_data,
                roi_config,
                output_video_path,
                progress_callback=video_progress,
                zone_ids=zone_ids  # ← Measurement Zone内IDのみ描画
            )

            progress_bar.progress(100)
            progress_text.text("✅ 全ての処理が完了しました！")

            # サマリー取得
            summary = analyzer.get_analysis_summary()

            # 結果を保存
            st.session_state.analysis_results = {
                'summary': summary,
                'df': df,
                'output_video_path': output_video_path,
                'output_filename': output_filename
            }

        except Exception as e:
            st.error(f"❌ 解析エラー: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
            return

    # 解析結果を表示
    results = st.session_state.analysis_results
    summary = results['summary']
    df = results['df']
    output_video_path = results['output_video_path']
    output_filename = results['output_filename']

    # カスタムCSS適用
    load_css()

    # タブ作成
    tab1, tab2, tab3 = st.tabs(["📊 ダッシュボード", "🎬 動画確認", "📄 詳細データ"])

    # --- Tab 1: ダッシュボード ---
    with tab1:
        st.markdown("### 📈 分析サマリー")
        
        # メトリクス
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("検出人数", f"{summary['total_persons_detected']} 人")
        with col2:
            st.metric("ROI滞在人数", f"{summary['persons_entered_roi']} 人")
        with col3:
            st.metric("平均滞在時間", f"{summary['average_dwell_time']} 秒")
        with col4:
            st.metric("最大滞在時間", f"{summary['max_dwell_time']} 秒")

        st.markdown("---")
        
        # グラフ表示
        if not df.empty:
            col_chart1, col_chart2 = st.columns(2)
            
            with col_chart1:
                st.markdown("#### ⏱️ 滞在時間分布")
                # ヒストグラム用のデータ作成
                if 'Dwell Time (sec)' in df.columns:
                    # 1秒刻みのビンを作成
                    max_time = int(df['Dwell Time (sec)'].max()) + 1
                    bins = range(0, max_time + 2, 1)
                    hist_data = pd.cut(df['Dwell Time (sec)'], bins=bins).value_counts().sort_index()
                    st.bar_chart(hist_data, color="#0068c9")
                    st.caption("横軸: 滞在時間(秒) / 縦軸: 人数")

            with col_chart2:
                st.markdown("#### 🚶 来店タイミング (時系列)")
                if 'Enter Time (sec)' in df.columns:
                    # 5秒刻みのビンを作成
                    video_duration = st.session_state.video_info['duration']
                    bins = range(0, int(video_duration) + 5, 5)
                    time_data = pd.cut(df['Enter Time (sec)'], bins=bins).value_counts().sort_index()
                    st.bar_chart(time_data, color="#ffaa00")
                    st.caption("横軸: 動画経過時間(秒) / 縦軸: 来店人数")
        else:
            st.info("データがありません")

    # --- Tab 2: 動画確認 ---
    with tab2:
        col_vid1, col_vid2 = st.columns([2, 1])
        
        with col_vid1:
            st.markdown("### 🎬 解析済み動画")
            try:
                with open(output_video_path, 'rb') as video_file:
                    video_bytes = video_file.read()
                    st.video(video_bytes)
            except Exception as video_error:
                st.warning(f"⚠️ 動画プレビューエラー: {video_error}")

        with col_vid2:
            st.markdown("### 💾 ダウンロード")
            st.info("解析結果の動画をダウンロードします。")
            with open(output_video_path, "rb") as video_file:
                st.download_button(
                    label="📥 動画をダウンロード (MP4)",
                    data=video_file,
                    file_name=output_filename,
                    mime="video/mp4",
                    use_container_width=True
                )

    # --- Tab 3: 詳細データ ---
    with tab3:
        st.markdown("### 📄 滞在時間データ一覧")
        
        col_data1, col_data2 = st.columns([3, 1])
        with col_data1:
            if not df.empty:
                st.dataframe(df, use_container_width=True, height=400)
            else:
                st.info("データがありません")
        
        with col_data2:
            st.markdown("### 💾 CSV出力")
            st.info("分析データをCSV形式でダウンロードします。")
            if not df.empty:
                csv = df.to_csv(index=False, encoding='utf-8-sig')
                st.download_button(
                    label="📥 CSVをダウンロード",
                    data=csv,
                    file_name="tracking_data.csv",
                    mime="text/csv",
                    use_container_width=True
                )

    # 最初に戻るボタン
    st.markdown("---")
    if st.button("🏠 最初に戻る（新しい動画を解析）", use_container_width=True):
        reset_session()
        st.rerun()


def extract_roi_from_canvas(canvas_result, scale, default_roi):
    """
    Canvas JSON から ROI座標を抽出

    Args:
        canvas_result: st_canvasの結果
        scale: 表示スケール
        default_roi: デフォルトROI座標

    Returns:
        ROI座標辞書
    """
    if canvas_result.json_data is not None:
        objects = canvas_result.json_data.get("objects", [])
        if len(objects) > 0:
            rect = objects[-1]
            x1 = int(rect["left"] / scale)
            y1 = int(rect["top"] / scale)
            x2 = int((rect["left"] + rect["width"]) / scale)
            y2 = int((rect["top"] + rect["height"]) / scale)
            return {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}

    return default_roi


def create_zone_overlay(zone_roi, scale):
    """
    ロック済み測定ゾーンのCanvas表示用オブジェクト

    Args:
        zone_roi: 測定ゾーン座標
        scale: 表示スケール

    Returns:
        Canvas用オブジェクト辞書
    """
    return {
        "type": "rect",
        "stroke": "#FFFF00",
        "strokeWidth": 3,
        "strokeDashArray": [10, 5],  # 破線
        "fill": "rgba(255, 255, 0, 0.1)",
        "left": int(zone_roi['x1'] * scale),
        "top": int(zone_roi['y1'] * scale),
        "width": int((zone_roi['x2'] - zone_roi['x1']) * scale),
        "height": int((zone_roi['y2'] - zone_roi['y1']) * scale),
        "selectable": False  # 選択不可
    }


def main():
    # カスタムCSSを適用（全ステージ共通）
    load_css()

    # サイドバー: 現在のステージ表示
    with st.sidebar:
        # ホームボタンを追加
        if st.button("🏠 ホームに戻る", use_container_width=True):
            reset_session()
            st.rerun()
        
        st.header("📍 進行状況")

        # ステージインジケーター
        stages = ["動画アップロード", "ROI設定", "解析結果"]
        for i, stage_name in enumerate(stages, 1):
            if i < st.session_state.stage:
                st.success(f"✅ {stage_name}")
            elif i == st.session_state.stage:
                st.info(f"▶️ {stage_name}")
            else:
                st.text(f"⏸️ {stage_name}")

        st.markdown("---")

        # システム情報
        st.markdown("### システム情報")
        st.markdown("""
        - **検出モデル**: YOLOv8
        - **トラッキング**: BoxMOT DeepOcSort
        - **出力形式**: MP4動画 + CSV
        """)

    # メインエリア: ステージに応じた画面を表示
    if st.session_state.stage == 1:
        stage_1_upload()
    elif st.session_state.stage == 2:
        stage_2_roi()
    elif st.session_state.stage == 3:
        stage_3_analysis()


if __name__ == "__main__":
    main()
