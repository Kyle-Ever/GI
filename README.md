# 棚前消費者行動分析システム (MVP版)

日本のスーパーマーケットにおける消費者の棚前行動を定量化するシステムのMVP実装です。

## 機能

- **人物検出・トラッキング**: YOLOv8による高精度な人物検出とID付与
- **エリア判定**: 指定した棚前エリア（ROI）への侵入・退出検知
- **滞在時間計測**: 各消費者のエリア内滞在時間を自動計測
- **可視化**: 解析結果を動画にオーバーレイ表示
- **データ出力**: CSV形式でのデータエクスポート

## セットアップ

### 1. 環境要件

- Python 3.9以上
- GPU推奨（CUDA対応のNVIDIA GPU）
  - CPU動作も可能ですが処理速度が遅くなります

### 2. 依存パッケージのインストール

**方法A: バッチファイルを使用（Windows）**
```
setup.bat をダブルクリック
```

**方法B: コマンドラインから**
```bash
pip install -r requirements.txt
```

### 3. YOLOv8モデルのダウンロード

初回実行時に自動でダウンロードされます（約6MB）

## 使い方

### アプリケーション起動

**方法A: バッチファイルを使用（Windows）**
```
start_app.bat をダブルクリック
```

**方法B: コマンドラインから**
```bash
streamlit run app.py
```

ブラウザが自動で開き、UIが表示されます。

### 解析手順

1. **動画アップロード**: サイドバーから解析対象の動画ファイルを選択
2. **ROI設定**: スライダーで棚前エリアの座標を調整
   - プレビュー画面で位置を確認しながら設定
3. **解析実行**: 「解析開始」ボタンをクリック
4. **結果確認**:
   - 解析済み動画を再生
   - CSV形式のデータを確認
   - 各ファイルをダウンロード

## 出力データ

### CSVフォーマット

| カラム名 | 説明 |
|---------|------|
| ID | 消費者のユニークID |
| Enter Time (sec) | エリア侵入時刻（秒） |
| Exit Time (sec) | エリア退出時刻（秒） |
| Dwell Time (sec) | 滞在時間（秒） |

## プロジェクト構造

```
version1/
├── documents/
│   └── prd.md              # 製品要求定義書
├── src/
│   ├── __init__.py
│   ├── detector.py         # 人物検出・トラッキング
│   ├── analyzer.py         # ROI判定・時間計測
│   ├── visualizer.py       # 動画オーバーレイ描画
│   └── utils.py            # ユーティリティ関数
├── storage/
│   ├── input/              # アップロード動画
│   ├── output/             # 解析済み動画
│   └── csv/                # CSV出力
├── app.py                  # Streamlitメインアプリ
├── config.yaml             # 設定ファイル
├── requirements.txt        # 依存パッケージ
├── task.md                 # タスク管理
└── README.md
```

## トラブルシューティング

### GPUが認識されない場合

`config.yaml`の`yolo.device`を`cpu`に変更してください。

```yaml
yolo:
  device: "cpu"
```

### 動画が読み込めない場合

対応形式: MP4, AVI, MOV
コーデックによっては変換が必要な場合があります。

## 技術スタック

- **UI**: Streamlit
- **物体検出**: YOLOv8 (Ultralytics)
- **トラッキング**: BoT-SORT / ByteTrack
- **画像処理**: OpenCV
- **データ処理**: Pandas

## ライセンス

内部使用のみ

## 開発者向け情報

### テスト実行

**方法A: バッチファイルを使用（Windows）**
```
run_tests.bat をダブルクリック
```

**方法B: コマンドラインから**
```bash
PYTHONIOENCODING=utf-8 python test_modules.py
```

### タスク管理

詳細な開発タスクは `task.md` を参照してください。

### バッチファイル一覧（Windows用）

- **setup.bat**: 初回セットアップ（依存パッケージインストール）
- **start_app.bat**: アプリケーション起動
- **run_tests.bat**: 単体テスト実行
