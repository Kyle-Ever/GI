# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a MVP (Minimum Viable Product) system for analyzing consumer behavior in front of supermarket shelves in Japan. It uses YOLOv8 for person detection and tracking, calculates dwell time in a designated Region of Interest (ROI), and outputs results as annotated videos and CSV data.

**Technology Stack**: Streamlit (UI) + YOLOv8 (Detection) + BoxMOT DeepOcSort (Tracking) + OSNet (ReID) + OpenCV (Video Processing) + Pandas (Data Export)

## Development Commands

### Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Optional: Manual ReID model download (if auto-download fails)
python download_reid_model.py
```

### Run Application
```bash
streamlit run app.py
```

### Run Tests
```bash
# Windows environment - UTF-8 encoding required
PYTHONIOENCODING=utf-8 python test_modules.py
```

### Syntax Check
```bash
python -m py_compile src/detector.py src/analyzer.py src/visualizer.py src/utils.py app.py
```

### Verify ReID Model Setup
```bash
# Check if ReID model is properly installed and functional
python verify_reid_setup.py
```

## Architecture Overview

### Core Processing Pipeline

The system follows a three-stage pipeline architecture:

1. **Detection & Tracking** (`src/detector.py`)
   - Uses YOLOv8 for person detection (`model()`)
   - Uses BoxMOT DeepOcSort with OSNet ReID for tracking (`tracker.update()`)
   - Returns tracking results: frame-by-frame detections with persistent IDs
   - Calculates foot position (bottom-center of bounding box) for ROI judgment

2. **ROI Analysis** (`src/analyzer.py`)
   - Processes tracking results to determine ROI entry/exit
   - Maintains state dictionary: `{track_id: {'in': timestamp, 'out': timestamp}}`
   - Key logic: Only marks entry when `is_inside` transitions from False→True
   - Generates CSV with ID, Enter Time, Exit Time, Dwell Time

3. **Visualization** (`src/visualizer.py`)
   - Replays original video frame-by-frame
   - Draws bounding boxes with color coding (green=outside ROI, red=inside ROI)
   - Overlays ROI rectangle and ID labels

### Data Flow

```
Video Upload → PersonDetector.detect_and_track()
           → ROIAnalyzer.analyze_tracking_results()
           → VideoVisualizer.create_annotated_video()
           → Output (annotated video + CSV)
```

### Configuration System

All system parameters are centralized in `config.yaml`:

- **YOLO settings** (detection only):
  - Model: `yolov8m.pt` (medium model for better accuracy)
  - Confidence threshold: 0.4 (relaxed for BoxMOT)
  - IoU threshold: 0.45
  - Device: GPU (0) or CPU
  - Classes: [0] (person only)

- **BoxMOT settings** (tracking with ReID):
  - ReID model: `osnet_x0_25_msmt17.pt` (OSNet lightweight, auto-downloads on first use)
  - `max_age: 90` - Track buffer (3 sec @ 30fps)
  - `iou_threshold: 0.6` - Matching threshold for spatial overlap
  - `half: true` - FP16 GPU acceleration

- **ROI defaults**: Initial coordinates (x1, y1, x2, y2)
- **Visualization**: Colors for different states (BGR format)
- **Output paths**: Directories for videos and CSV files

To switch between GPU and CPU:
```yaml
yolo:
  device: 0      # GPU
  # device: "cpu" # CPU mode
```

### Critical Implementation Details

**ROI Judgment Logic** (`analyzer.py`):
- Uses **foot area** (bottom 15% of bounding box), not foot position point or centroid
- Intersection-based detection: Checks if foot area overlaps with ROI rectangle
- State machine: Tracks `is_inside` flag per ID to prevent duplicate IN/OUT records
- Entry trigger: Only records IN when transitioning from `is_inside=False` to `is_inside=True`
- Exit trigger: Only records OUT when transitioning from `is_inside=True` to `is_inside=False`
- Final frame handling: Sets `out` time for persons still inside ROI at video end

**ID Persistence and Renumbering**:
- BoxMOT DeepOcSort provides persistent IDs with OSNet ReID model (`osnet_x0_25_msmt17.pt`)
- OSNet is a person re-identification model trained on Market-1501/MSMT17 datasets
- ReID enables tracking through occlusions by matching appearance features
- **ID renumbering**: Detector converts BoxMOT's arbitrary IDs (e.g., 47, 231) to sequential IDs (1, 2, 3...)
- Renumbering logic: Uses `id_map` dictionary to maintain mapping between raw tracker IDs and display IDs
- `next_id` counter ensures sequential numbering starting from 1

**Color Coding in Visualization**:
- ROI frame: Yellow `[255, 255, 0]` (BGR)
- Person outside ROI: Green `[0, 255, 0]`
- Person inside ROI: Red `[0, 0, 255]`

### Streamlit UI Structure

**app.py** implements a single-page layout:
- Sidebar: File uploader + ROI selection (st_cropper for visual feedback + number_input for coordinate adjustment) + Execute button
- Main area: Video info → ROI preview → Progress bars → Results (metrics + table + video player + download buttons)

**State management**: Uses Streamlit's session state for temporary video file storage and uploaded file tracking

### UI Component History

**Current Implementation** (`app.py`):
- Uses `streamlit-drawable-canvas` for ROI selection
- Canvas-based rectangle drawing with JSON object extraction
- Includes scale factor calculations for display/original coordinate mapping
- ROI format: `{x1, y1, x2, y2}` (integer pixel coordinates)

**Note**: If `streamlit-drawable-canvas` compatibility issues arise with future Streamlit versions, consider migrating to `streamlit-cropper` as an alternative (library was archived in March 2025)

## Testing Strategy

**Unit tests** (`test_modules.py`):
- Tests core logic in isolation (ROI judgment, CSV generation, utilities)
- Uses mock data, no actual video processing
- Run with UTF-8 encoding on Windows

**Integration tests** (`TEST_GUIDE.md`):
- Manual testing via Streamlit UI
- Requires actual test video files
- Validates end-to-end workflow and precision

## Key Constraints & Assumptions

- **Input**: Pre-recorded video files only (no real-time camera support in MVP)
- **ROI**: Single rectangular region only
- **Person detection**: COCO class 0 (person) only, filters out other objects
- **Output**: One CSV row per ROI entry/exit event per person

## Common Gotchas

1. **Model downloads**: First run auto-downloads two models:
   - YOLOv8 detection model: `yolov8m.pt` (~52MB) - downloaded to Ultralytics cache
   - OSNet ReID model: `osnet_x0_25_msmt17.pt` (~2.5MB) - downloaded to torch cache
2. **OpenCV color format**: All colors in `config.yaml` are BGR, not RGB
3. **Tracking results structure**: BoxMOT returns numpy array with tracking info per detection
4. **CSV encoding**: Uses `utf-8-sig` (with BOM) for Excel compatibility on Japanese systems
5. **Progress callbacks**: In `detector.py` and `visualizer.py`, progress_callback functions are used for Streamlit progress bars - ensure they're called with correct (current, total) parameters
6. **ID numbering**: Display IDs (1, 2, 3...) are different from BoxMOT's raw tracking IDs - always use the renumbered IDs in output
7. **Foot area vs foot position**: ROI detection uses foot area (15% of bbox height), not a single point - ensures more robust detection

## File Modification Guidelines

When modifying core logic:

- **detector.py**:
  - Changes affect tracking quality and ID persistence
  - ID renumbering logic: Modifying `id_map` or `next_id` affects all downstream components
  - Frame-by-frame processing: YOLO detection (`model()`) followed by BoxMOT tracking (`tracker.update()`)
  - BoxMOT integration: Uses DeepOcSort with OSNet ReID model for appearance-based tracking
  - Foot position calculation: `(x1 + x2) / 2, y2` - stored for backward compatibility but analyzer uses foot area instead
- **analyzer.py**:
  - ROI judgment uses **foot area intersection** (15% of bbox height), not point-in-rectangle
  - State machine (`is_inside` flag) is critical - test all transition cases (outside→inside, inside→outside)
  - CSV output only includes complete IN/OUT pairs - persons without both are excluded
  - Foot area calculation: `foot_y1 = bbox['y2'] - (box_height * 0.15)`
- **visualizer.py**:
  - Frame-by-frame processing - ensure loop indices match tracking_results length
  - Uses original video frames, not YOLO-processed frames
  - Reads video twice: once in detector, once in visualizer
- **config.yaml**:
  - All color values must be valid BGR tuples [0-255, 0-255, 0-255]
  - BoxMOT section controls tracking parameters (reid_model, track_buffer, match_thresh, etc.)
  - Adjusting `track_buffer` (max_age) affects occlusion handling (higher = better occlusion, more ID switches risk)
  - `match_thresh` (iou_threshold) balance: lower = more matches but more false positives
- **custom_tracker.yaml.legacy** (deprecated):
  - Legacy BoT-SORT configuration from YOLOv8 tracking
  - No longer used with BoxMOT, kept for reference only

When adding features:
- Extend `config.yaml` for new parameters
- Update `test_modules.py` with corresponding test cases
- Document in `TEST_GUIDE.md` if manual verification needed
- If changing ROI logic, update both `analyzer.py` and corresponding tests
