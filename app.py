"""
Golf Course Feature Segmentation Tool
======================================
Interactive Gradio app for semi-automatic / manual segmentation of golf
course features on satellite imagery, with KML export.

Usage:  python app.py
"""

import gradio as gr
import numpy as np
import cv2
import os
import zipfile
import tempfile
from PIL import Image

from config import (
    FEATURE_TYPES, FEATURE_COLORS_BGR, FEATURE_CHOICES,
    get_feature_code, build_filename,
)
from geo_utils import GeoTransform
from kml_export import export_all
from vectorize import mask_to_polygon, smooth_polygon

# ── SAM (optional) ──────────────────────────────────────────────────────
SAM_AVAILABLE = False
_segmenter = None


def _try_load_sam(model_path, model_type="vit_b"):
    global SAM_AVAILABLE, _segmenter

    # 1) check torch
    try:
        import torch
    except ImportError:
        SAM_AVAILABLE = False
        return (
            "未安装 PyTorch，无法使用 SAM。\n"
            "请运行: pip install torch torchvision\n"
            "当前使用手动描边模式。"
        )

    # 2) check segment_anything
    try:
        from segment_anything import sam_model_registry, SamPredictor  # noqa: F401
    except ImportError:
        SAM_AVAILABLE = False
        return (
            "未安装 segment-anything 包。\n"
            "请运行: pip install git+https://github.com/facebookresearch/segment-anything.git\n"
            "当前使用手动描边模式。"
        )

    # 3) check model file
    if not os.path.isfile(model_path):
        SAM_AVAILABLE = False
        return (
            f"找不到模型文件: {model_path}\n"
            "请下载 SAM 权重文件放到项目目录（见 README），或切换到手动模式。"
        )

    # 4) load model
    try:
        from segmentation import SAMSegmenter
        _segmenter = SAMSegmenter(
            model_type=model_type, checkpoint_path=model_path
        )
        SAM_AVAILABLE = True
        return f"SAM 加载成功  |  设备: {_segmenter.device}"
    except BaseException as e:
        SAM_AVAILABLE = False
        _segmenter = None
        return f"SAM 加载失败: {type(e).__name__}: {e}\n当前使用手动描边模式。"


# ── State helpers ────────────────────────────────────────────────────────
def _new_state():
    return {
        "image": None,            # (H,W,3) uint8 RGB
        "geo_transform": None,    # GeoTransform
        "features": [],           # confirmed features
        "cur_points": [],         # [{x, y, label}, ...]
        "cur_mask": None,         # (H,W) bool or None
        "cur_feat_code": None,    # feature type when editing started
        "feat_counters": {},      # (hole, type_code) -> next index
        "zoom": 1.0,             # zoom level
        "pan_x": 0.5,           # pan center x (0~1 ratio of image width)
        "pan_y": 0.5,           # pan center y (0~1 ratio of image height)
        "nav_mode": False,       # True = map navigation, False = annotation
    }


# ── Zoom / Pan helpers ─────────────────────────────────────────────────
def _get_view_rect(state):
    """Return (x1, y1, x2, y2) crop rectangle in original image coords."""
    img = state.get("image")
    if img is None:
        return 0, 0, 1, 1
    h, w = img.shape[:2]
    zoom = state.get("zoom", 1.0)
    pan_x = state.get("pan_x", 0.5)
    pan_y = state.get("pan_y", 0.5)

    vw = w / zoom
    vh = h / zoom
    cx = pan_x * w
    cy = pan_y * h

    x1 = int(max(0, cx - vw / 2))
    y1 = int(max(0, cy - vh / 2))
    x2 = int(min(w, x1 + vw))
    y2 = int(min(h, y1 + vh))
    x1 = int(max(0, x2 - vw))
    y1 = int(max(0, y2 - vh))
    return x1, y1, x2, y2


def _view_to_orig(state, vx, vy, display_shape):
    """Convert click coords on the displayed (zoomed) image back to original."""
    x1, y1, x2, y2 = _get_view_rect(state)
    disp_h, disp_w = display_shape[:2]
    orig_x = x1 + vx * (x2 - x1) / disp_w
    orig_y = y1 + vy * (y2 - y1) / disp_h
    return int(round(orig_x)), int(round(orig_y))


# ── Overlay drawing ─────────────────────────────────────────────────────
def _draw_overlay(state, feat_code="G"):
    img = state.get("image")
    if img is None:
        return None

    canvas = img.copy()
    overlay = img.copy()

    # confirmed features
    for f in state.get("features", []):
        c = FEATURE_COLORS_BGR.get(f["type"], (200, 200, 200))
        pts = f.get("pixel_coords")
        if not pts or len(pts) < 2:
            continue
        arr = np.array(pts, dtype=np.int32)
        if FEATURE_TYPES[f["type"]]["geometry"] == "polygon":
            cv2.fillPoly(overlay, [arr], c)
            cv2.polylines(overlay, [arr], True, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.polylines(overlay, [arr], False, c, 2, cv2.LINE_AA)

    canvas = cv2.addWeighted(canvas, 0.55, overlay, 0.45, 0)

    # current SAM mask
    mask = state.get("cur_mask")
    if mask is not None:
        mc = np.array(FEATURE_COLORS_BGR.get(feat_code, (0, 255, 0)))
        mask_layer = np.zeros_like(canvas)
        mask_layer[mask > 0] = mc
        canvas = cv2.addWeighted(canvas, 0.7, mask_layer, 0.3, 0)
        contours, _ = cv2.findContours(
            (mask > 0).astype(np.uint8) * 255,
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(canvas, contours, -1, (255, 255, 255), 2)

    # current click points
    pts = state.get("cur_points", [])
    for p in pts:
        colour = (0, 255, 0) if p["label"] == 1 else (0, 0, 255)
        cv2.circle(canvas, (p["x"], p["y"]), 7, colour, -1, cv2.LINE_AA)
        cv2.circle(canvas, (p["x"], p["y"]), 9, (255, 255, 255), 2, cv2.LINE_AA)

    # lines between points (only in manual mode, not when SAM mask is active)
    if len(pts) >= 2 and state.get("cur_mask") is None:
        line_pts = [(p["x"], p["y"]) for p in pts]
        for i in range(len(line_pts) - 1):
            cv2.line(canvas, line_pts[i], line_pts[i + 1],
                     (0, 255, 255), 2, cv2.LINE_AA)

    # apply zoom crop
    zoom = state.get("zoom", 1.0)
    if zoom > 1.0:
        x1, y1, x2, y2 = _get_view_rect(state)
        canvas = canvas[y1:y2, x1:x2]
        canvas = cv2.resize(canvas, (img.shape[1], img.shape[0]),
                            interpolation=cv2.INTER_LINEAR)

    return canvas


# ── Features table helper ───────────────────────────────────────────────
def _features_table(state):
    rows = []
    for i, f in enumerate(state.get("features", []), 1):
        rows.append([
            i,
            f.get("name", ""),
            FEATURE_TYPES[f["type"]]["name"],
            f.get("hole", ""),
            len(f.get("pixel_coords", [])),
        ])
    return rows


# ── Event handlers ───────────────────────────────────────────────────────
def on_load_model(model_path, model_type):
    return _try_load_sam(model_path, model_type)


def on_load_image(file_obj, state):
    if file_obj is None:
        return None, state, "请上传 GeoTIFF 卫星图文件"

    state = _new_state()
    filepath = file_obj if isinstance(file_obj, str) else file_obj.name

    try:
        gt, img = GeoTransform.from_geotiff(filepath)
        state["image"] = img
        state["geo_transform"] = gt
    except Exception as e:
        return None, state, f"GeoTIFF 读取失败: {e}"

    if SAM_AVAILABLE and _segmenter:
        try:
            _segmenter.set_image(img)
        except Exception:
            pass

    h, w = img.shape[:2]
    msg = f"加载成功: {w} x {h} px"
    msg += f"\n范围: W{gt.west:.6f}  E{gt.east:.6f}  S{gt.south:.6f}  N{gt.north:.6f}"
    mode = "SAM 自动分割" if (SAM_AVAILABLE and _segmenter and _segmenter.is_ready) else "手动描边"
    msg += f"\n当前模式: {mode}"
    return img, state, msg


def _auto_confirm_current(state, course_name, hole_code, feat_str):
    """Silently confirm the current feature if mask exists.
    Uses the feature type that was active when editing started (cur_feat_code),
    not the current dropdown value, to avoid mislabeling when user switches type."""
    saved_fcode = state.get("cur_feat_code")
    fcode = saved_fcode if saved_fcode else get_feature_code(feat_str)
    geom = FEATURE_TYPES[fcode]["geometry"]

    if state.get("cur_mask") is not None and geom == "polygon":
        pixel_coords = mask_to_polygon(state["cur_mask"])
        if pixel_coords is None:
            return False, ""
    else:
        return False, ""

    gt = state.get("geo_transform")
    if gt is None:
        return False, ""

    geo_coords = gt.pixels_to_geo(pixel_coords)
    counters = state.setdefault("feat_counters", {})
    key = (hole_code, fcode)
    if FEATURE_TYPES[fcode]["has_index"]:
        counters[key] = counters.get(key, 0) + 1
        fidx = counters[key]
    else:
        fidx = 1

    name = build_filename(course_name, hole_code, fcode, fidx)
    feature = {
        "type": fcode,
        "hole": hole_code,
        "index": fidx,
        "geometry": geom,
        "pixel_coords": pixel_coords,
        "geo_coords": geo_coords,
        "name": name,
    }
    state.setdefault("features", []).append(feature)
    state["cur_points"] = []
    state["cur_mask"] = None
    state["cur_feat_code"] = None
    return True, name


def on_click(state, feat_str, pt_mode, course_name, hole_code, evt: gr.SelectData):
    if state.get("image") is None:
        return None, state, "请先加载图片"

    idx = evt.index
    vx, vy = int(idx[0]), int(idx[1])
    img = state["image"]
    zoom = state.get("zoom", 1.0)
    if zoom > 1.0:
        x, y = _view_to_orig(state, vx, vy, img.shape)
    else:
        x, y = vx, vy

    # Map navigation mode: click to pan
    if state.get("nav_mode"):
        h, w = img.shape[:2]
        state["pan_x"] = x / w
        state["pan_y"] = y / h
        fcode = get_feature_code(feat_str)
        display = _draw_overlay(state, fcode)
        return display, state, f"地图操控模式  |  视图中心已移动到 ({x}, {y})"

    label = 1 if "前景" in pt_mode else 0
    fcode = get_feature_code(feat_str)
    geom = FEATURE_TYPES[fcode]["geometry"]

    # Auto-confirm: if a mask exists and the new foreground click is outside
    # the current mask, automatically save the current feature and start fresh.
    cur_mask = state.get("cur_mask")
    auto_msg = ""
    if (cur_mask is not None and label == 1
            and 0 <= y < cur_mask.shape[0] and 0 <= x < cur_mask.shape[1]
            and not cur_mask[y, x]):
        confirmed, conf_name = _auto_confirm_current(
            state, course_name, hole_code, feat_str)
        if confirmed:
            auto_msg = f"（已自动确认: {conf_name}）"

    # Record which feature type this editing session is for
    if not state.get("cur_points") and state.get("cur_feat_code") is None:
        state["cur_feat_code"] = fcode

    state.setdefault("cur_points", []).append({"x": x, "y": y, "label": label})

    # SAM auto-segmentation for polygon features
    if (SAM_AVAILABLE and _segmenter and _segmenter.is_ready
            and geom == "polygon"):
        pts = [(p["x"], p["y"]) for p in state["cur_points"]]
        lbl = [p["label"] for p in state["cur_points"]]
        try:
            mask, score, _, _ = _segmenter.predict(pts, lbl)
            state["cur_mask"] = mask
            msg = f"SAM 分割完成  置信度 {score:.3f}  |  点击数 {len(pts)}"
        except Exception as e:
            state["cur_mask"] = None
            msg = f"SAM 失败: {e}"
    else:
        mode_label = "手动" if geom == "polygon" else "线要素"
        msg = f"{mode_label}模式  |  已添加 {len(state['cur_points'])} 个点  ({x}, {y})"

    if auto_msg:
        msg = auto_msg + "  " + msg

    display = _draw_overlay(state, fcode)
    return display, state, msg


def on_confirm(state, course_name, hole_code, feat_str):
    if not state.get("cur_points") and state.get("cur_mask") is None:
        tbl = _features_table(state)
        return state, tbl, "没有待确认的要素"

    fcode = get_feature_code(feat_str)
    geom = FEATURE_TYPES[fcode]["geometry"]

    # pixel coords
    if state.get("cur_mask") is not None and geom == "polygon":
        pixel_coords = mask_to_polygon(state["cur_mask"])
        if pixel_coords is None:
            tbl = _features_table(state)
            return state, tbl, "无法从 mask 提取轮廓"
    else:
        pixel_coords = [(p["x"], p["y"]) for p in state["cur_points"]]
        if geom == "polygon" and len(pixel_coords) >= 3:
            if pixel_coords[0] != pixel_coords[-1]:
                pixel_coords.append(pixel_coords[0])
        if len(pixel_coords) < (3 if geom == "polygon" else 2):
            tbl = _features_table(state)
            return state, tbl, f"点数不足 (最少 {'3' if geom == 'polygon' else '2'} 个)"

    # geo coords
    gt = state.get("geo_transform")
    if gt is None:
        tbl = _features_table(state)
        return state, tbl, "未设置地理坐标范围！请在 Step 1 中填写"

    geo_coords = gt.pixels_to_geo(pixel_coords)

    # feature index
    counters = state.setdefault("feat_counters", {})
    key = (hole_code, fcode)
    if FEATURE_TYPES[fcode]["has_index"]:
        counters[key] = counters.get(key, 0) + 1
        fidx = counters[key]
    else:
        fidx = 1

    name = build_filename(course_name, hole_code, fcode, fidx)
    feature = {
        "type": fcode,
        "hole": hole_code,
        "index": fidx,
        "geometry": geom,
        "pixel_coords": pixel_coords,
        "geo_coords": geo_coords,
        "name": name,
    }
    state.setdefault("features", []).append(feature)

    # reset current editing state
    state["cur_points"] = []
    state["cur_mask"] = None

    tbl = _features_table(state)
    return state, tbl, f"已确认: {name}  ({len(pixel_coords)} 顶点)"


def on_clear_current(state, feat_str):
    """Clear only the current in-progress annotation."""
    state["cur_points"] = []
    state["cur_mask"] = None
    state["cur_feat_code"] = None
    fcode = get_feature_code(feat_str)
    return _draw_overlay(state, fcode), state, "已清除当前编辑"


_clear_confirm_time = [0]


def on_clear_all(state, feat_str):
    """Clear ALL confirmed features and current annotation.
    Requires two clicks within 3 seconds to confirm."""
    import time
    now = time.time()
    if now - _clear_confirm_time[0] > 3:
        _clear_confirm_time[0] = now
        fcode = get_feature_code(feat_str)
        tbl = _features_table(state)
        gr.Warning("再次点击「清除全部」以确认清除（3秒内有效）")
        return _draw_overlay(state, fcode), state, tbl, "⚠️ 请再次点击「清除全部」确认"

    _clear_confirm_time[0] = 0
    state["features"] = []
    state["cur_points"] = []
    state["cur_mask"] = None
    state["cur_feat_code"] = None
    state["feat_counters"] = {}
    fcode = get_feature_code(feat_str)
    tbl = _features_table(state)
    return _draw_overlay(state, fcode), state, tbl, "已清除所有标注"


def on_undo(state, feat_str):
    fcode = get_feature_code(feat_str)
    pts = state.get("cur_points", [])

    # If no current points, undo the last confirmed feature
    if not pts:
        features = state.get("features", [])
        if not features:
            return _draw_overlay(state, fcode), state, "无可撤销的操作"
        removed = features.pop()
        state["features"] = features
        display = _draw_overlay(state, fcode)
        return display, state, f"已撤销确认的要素: {removed.get('name', '?')}"

    pts.pop()
    state["cur_points"] = pts

    geom = FEATURE_TYPES[fcode]["geometry"]

    if SAM_AVAILABLE and _segmenter and _segmenter.is_ready and geom == "polygon" and pts:
        try:
            p = [(pt["x"], pt["y"]) for pt in pts]
            l = [pt["label"] for pt in pts]
            mask, _, _, _ = _segmenter.predict(p, l)
            state["cur_mask"] = mask
        except Exception:
            state["cur_mask"] = None
    else:
        state["cur_mask"] = None

    if not pts:
        state["cur_feat_code"] = None

    display = _draw_overlay(state, fcode)
    return display, state, f"已撤销  |  剩余 {len(pts)} 个点"


def on_delete(state, del_idx, feat_str):
    features = state.get("features", [])
    idx = int(del_idx) - 1
    if 0 <= idx < len(features):
        removed = features.pop(idx)
        msg = f"已删除: {removed['name']}"
    else:
        msg = f"无效序号: {del_idx}"

    fcode = get_feature_code(feat_str)
    display = _draw_overlay(state, fcode)
    tbl = _features_table(state)
    return display, state, tbl, msg


def on_export(state, course_name):
    if not course_name or not course_name.strip():
        gr.Warning("请先填写「球场名称」再导出！")
        return state, None, "⚠️ 导出失败：未填写球场名称"

    if state.get("image") is None:
        gr.Warning("请先加载卫星图！")
        return state, None, "⚠️ 导出失败：未加载卫星图"

    # Auto-confirm current editing if there's an active mask
    if state.get("cur_mask") is not None:
        from vectorize import mask_to_polygon
        fcode = state.get("cur_feat_code") or "G"
        pixel_coords = mask_to_polygon(state["cur_mask"])
        gt = state.get("geo_transform")
        if pixel_coords and gt:
            geo_coords = gt.pixels_to_geo(pixel_coords)
            counters = state.setdefault("feat_counters", {})
            hole_code = "O1"
            key = (hole_code, fcode)
            if FEATURE_TYPES[fcode]["has_index"]:
                counters[key] = counters.get(key, 0) + 1
                fidx = counters[key]
            else:
                fidx = 1
            name = build_filename(course_name.strip(), hole_code, fcode, fidx)
            feature = {
                "type": fcode, "hole": hole_code, "index": fidx,
                "geometry": "polygon",
                "pixel_coords": pixel_coords, "geo_coords": geo_coords,
                "name": name,
            }
            state.setdefault("features", []).append(feature)
            state["cur_points"] = []
            state["cur_mask"] = None
            state["cur_feat_code"] = None

    features = state.get("features", [])
    if not features:
        gr.Warning("没有可导出的要素，请先在地图上标注并确认！")
        return state, None, "⚠️ 导出失败：没有已确认的标注要素"

    out_dir = tempfile.mkdtemp()
    try:
        paths = export_all(features, course_name.strip(), out_dir)
        zip_path = os.path.join(out_dir, f"{course_name.strip()}_KML.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in paths:
                zf.write(p, os.path.basename(p))
        listing = "\n".join(f"  {os.path.basename(p)}" for p in paths)
        msg = f"已导出 {len(paths)} 个 KML 文件:\n{listing}"
        return state, zip_path, msg
    except Exception as e:
        return state, None, f"导出失败: {e}"


def on_update_overlay(state, feat_str):
    fcode = get_feature_code(feat_str)
    return _draw_overlay(state, fcode)


def on_toggle_nav_mode(state):
    state["nav_mode"] = not state.get("nav_mode", False)
    if state["nav_mode"]:
        btn_text = "切换到 标注模式"
        mode_text = "当前: 地图操控模式（点击=平移，滚轮=缩放）"
    else:
        btn_text = "切换到 地图操控模式"
        mode_text = "当前: 标注模式（点击=标注）"
    return state, btn_text, mode_text


def on_nav_bridge(state, nav_json, feat_str):
    """Handle drag events from JavaScript."""
    import json
    try:
        data = json.loads(nav_json)
    except (json.JSONDecodeError, TypeError):
        return _draw_overlay(state, get_feature_code(feat_str)), state

    if data.get("action") == "drag":
        img = state.get("image")
        if img is None:
            return _draw_overlay(state, get_feature_code(feat_str)), state
        h, w = img.shape[:2]
        zoom = state.get("zoom", 1.0)
        dx_ratio = data.get("dx", 0) / (w / zoom) * 0.5
        dy_ratio = data.get("dy", 0) / (h / zoom) * 0.5
        state["pan_x"] = max(0.0, min(1.0, state.get("pan_x", 0.5) + dx_ratio))
        state["pan_y"] = max(0.0, min(1.0, state.get("pan_y", 0.5) + dy_ratio))

    fcode = get_feature_code(feat_str)
    return _draw_overlay(state, fcode), state


def on_zoom_change(state, zoom_val, feat_str):
    state["zoom"] = zoom_val
    fcode = get_feature_code(feat_str)
    return _draw_overlay(state, fcode), state


def on_pan(state, direction, feat_str):
    step = 0.1 / state.get("zoom", 1.0)
    px, py = state.get("pan_x", 0.5), state.get("pan_y", 0.5)
    if direction == "←":
        px = max(0.0, px - step)
    elif direction == "→":
        px = min(1.0, px + step)
    elif direction == "↑":
        py = max(0.0, py - step)
    elif direction == "↓":
        py = min(1.0, py + step)
    elif direction == "reset":
        px, py = 0.5, 0.5
        state["zoom"] = 1.0
    state["pan_x"] = px
    state["pan_y"] = py
    fcode = get_feature_code(feat_str)
    return _draw_overlay(state, fcode), state


# ── Build Gradio UI ─────────────────────────────────────────────────────
_NAV_JS = """
() => {
    if (window._navAttached) return;
    window._navAttached = true;

    let navMode = false;
    let dragging = false;
    let startX = 0, startY = 0;
    let accumDx = 0, accumDy = 0;
    let wheelTimer = null;

    const getImgContainer = () => document.querySelector('#map_image');
    const getNavInput = () => document.querySelector('#nav_bridge textarea');
    const getZoomSlider = () => document.querySelector('#zoom_slider input[type="range"]');

    function sendNavEvent(action, data) {
        const inp = getNavInput();
        if (!inp) return;
        const nativeSet = Object.getOwnPropertyDescriptor(
            window.HTMLInputElement.prototype, 'value').set;
        nativeSet.call(inp, JSON.stringify({action, ...data, _t: Date.now()}));
        inp.dispatchEvent(new Event('input', { bubbles: true }));
    }

    setInterval(() => {
        const modeEl = document.querySelector('#interact_mode_text textarea');
        if (modeEl) navMode = modeEl.value.includes('地图操控');
    }, 200);

    // Scroll wheel zoom (throttled: only fires after 150ms pause)
    document.addEventListener('wheel', (e) => {
        const container = getImgContainer();
        if (!container || !container.contains(e.target)) return;
        if (!navMode) return;
        e.preventDefault();
        e.stopPropagation();

        const slider = getZoomSlider();
        if (!slider) return;
        let val = parseFloat(slider.value);
        val += (e.deltaY < 0 ? 0.5 : -0.5);
        val = Math.max(1.0, Math.min(8.0, val));

        // Update slider visually immediately
        slider.value = val;

        // Throttle the actual Gradio event
        clearTimeout(wheelTimer);
        wheelTimer = setTimeout(() => {
            const nativeSet = Object.getOwnPropertyDescriptor(
                window.HTMLInputElement.prototype, 'value').set;
            nativeSet.call(slider, val);
            slider.dispatchEvent(new Event('input', { bubbles: true }));
            slider.dispatchEvent(new Event('change', { bubbles: true }));
        }, 150);
    }, { passive: false, capture: true });

    // Drag: accumulate during drag, send only on mouseup
    document.addEventListener('mousedown', (e) => {
        const container = getImgContainer();
        if (!container || !container.contains(e.target)) return;
        if (!navMode) return;
        if (e.button !== 0) return;
        dragging = true;
        startX = e.clientX;
        startY = e.clientY;
        accumDx = 0;
        accumDy = 0;
        e.preventDefault();
        container.style.cursor = 'grabbing';
    });

    document.addEventListener('mousemove', (e) => {
        if (!dragging) return;
        accumDx = e.clientX - startX;
        accumDy = e.clientY - startY;
    });

    document.addEventListener('mouseup', (e) => {
        if (!dragging) return;
        dragging = false;
        const container = getImgContainer();
        if (container) container.style.cursor = '';
        if (Math.abs(accumDx) > 2 || Math.abs(accumDy) > 2) {
            sendNavEvent('drag', {dx: accumDx, dy: accumDy});
        }
    });
}
"""


def create_app():
    with gr.Blocks(title="高尔夫球场要素分割工具") as app:
        state = gr.State(_new_state())

        gr.Markdown(
            "# 高尔夫球场要素分割工具\n"
            "在卫星图上 **点击标注** 各类要素，自动导出 KML 文件。\n"
            "支持 SAM 自动分割（需安装）与手动描边两种模式。"
        )

        # ── SAM model ───────────────────────────────────────────
        with gr.Accordion("SAM 模型设置（可选 — 不加载则使用手动模式）", open=False):
            with gr.Row():
                inp_model_path = gr.Textbox(
                    label="模型权重路径", value="sam_vit_h_4b8939.pth",
                    scale=3,
                )
                inp_model_type = gr.Dropdown(
                    ["vit_b", "vit_l", "vit_h"],
                    label="模型类型", value="vit_h", scale=1,
                )
                btn_load_model = gr.Button("加载 SAM", scale=1)
            txt_model_status = gr.Textbox(
                label="状态",
                value="未加载 SAM — 当前为手动描边模式",
                interactive=False,
            )

        # ── Step 1: load image ──────────────────────────────────
        with gr.Accordion("Step 1 — 加载 GeoTIFF 卫星图", open=True):
            inp_file = gr.File(
                label="上传 GeoTIFF 卫星图（自动提取坐标）",
                file_types=[".tif", ".tiff"],
            )
            btn_load_img = gr.Button("加载图片", variant="primary")

        # ── Step 2: workspace ───────────────────────────────────
        gr.Markdown("## Step 2 — 标注要素")
        with gr.Row():
            # left panel
            with gr.Column(scale=1, min_width=300):
                inp_course = gr.Textbox(
                    label="球场名称",
                    placeholder="例如 AndalusiaRiverside",
                )
                inp_hole = gr.Textbox(label="球洞代码", value="O1")
                inp_feat = gr.Dropdown(
                    choices=FEATURE_CHOICES,
                    label="要素类型",
                    value=FEATURE_CHOICES[0],  # G - 果岭
                )
                inp_pt_mode = gr.Radio(
                    ["前景点（包含）", "背景点（排除）"],
                    label="点击模式", value="前景点（包含）",
                    info="前景点＝点击目标区域内部（要这里）；背景点＝点击需排除的区域（不要这里）",
                )

                with gr.Row():
                    btn_confirm = gr.Button("确认", variant="primary", size="sm")
                    btn_undo = gr.Button("撤销", size="sm")
                    btn_clear_all = gr.Button("清除全部", variant="stop", size="sm")

                gr.Markdown("### 已标注要素")
                tbl_features = gr.Dataframe(
                    headers=["#", "名称", "类型", "球洞", "顶点数"],
                    datatype=["number", "str", "str", "str", "number"],
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    inp_del_idx = gr.Number(
                        label="删除序号", precision=0, minimum=1, value=1, scale=2
                    )
                    btn_delete = gr.Button("删除", size="sm", scale=1)

                btn_export = gr.Button(
                    "导出全部 KML", variant="primary"
                )
                out_file = gr.File(label="下载 KML 压缩包")

            # right panel — image
            with gr.Column(scale=3):
                with gr.Row():
                    btn_mode_toggle = gr.Button(
                        "切换到 地图操控模式", variant="secondary", size="sm", scale=2)
                    txt_interact_mode = gr.Textbox(
                        value="当前: 标注模式（点击=标注）",
                        interactive=False, scale=3, show_label=False,
                        elem_id="interact_mode_text")
                img_display = gr.Image(
                    label="卫星图 — 点击进行标注",
                    type="numpy",
                    elem_id="map_image",
                )
                with gr.Row():
                    sld_zoom = gr.Slider(
                        minimum=1.0, maximum=8.0, step=0.5, value=1.0,
                        label="缩放", scale=3, elem_id="zoom_slider",
                    )
                    btn_pan_reset = gr.Button("复位", size="sm", scale=1)
                # Hidden bridge for JS drag events
                nav_bridge = gr.Textbox(
                    visible=False, elem_id="nav_bridge")
                txt_status = gr.Textbox(label="状态", interactive=False)

        # ── wiring ──────────────────────────────────────────────
        btn_load_model.click(
            on_load_model,
            inputs=[inp_model_path, inp_model_type],
            outputs=[txt_model_status],
        )

        btn_load_img.click(
            on_load_image,
            inputs=[inp_file, state],
            outputs=[img_display, state, txt_status],
        )

        img_display.select(
            on_click,
            inputs=[state, inp_feat, inp_pt_mode, inp_course, inp_hole],
            outputs=[img_display, state, txt_status],
            queue=False,
        )

        btn_confirm.click(
            on_confirm,
            inputs=[state, inp_course, inp_hole, inp_feat],
            outputs=[state, tbl_features, txt_status],
        ).then(
            on_update_overlay,
            inputs=[state, inp_feat],
            outputs=[img_display],
        )

        btn_undo.click(
            on_undo,
            inputs=[state, inp_feat],
            outputs=[img_display, state, txt_status],
        )

        btn_clear_all.click(
            on_clear_all,
            inputs=[state, inp_feat],
            outputs=[img_display, state, tbl_features, txt_status],
        )

        btn_delete.click(
            on_delete,
            inputs=[state, inp_del_idx, inp_feat],
            outputs=[img_display, state, tbl_features, txt_status],
        )

        btn_export.click(
            on_export,
            inputs=[state, inp_course],
            outputs=[state, out_file, txt_status],
            queue=True,
            show_progress="full",
        )

        # mode toggle
        btn_mode_toggle.click(
            on_toggle_nav_mode,
            inputs=[state],
            outputs=[state, btn_mode_toggle, txt_interact_mode],
            queue=False,
        )

        # zoom & pan (queue=False for instant response)
        sld_zoom.change(
            on_zoom_change,
            inputs=[state, sld_zoom, inp_feat],
            outputs=[img_display, state],
            queue=False,
        )

        btn_pan_reset.click(
            on_pan,
            inputs=[state, gr.State("reset"), inp_feat],
            outputs=[img_display, state],
            queue=False,
        )

        # JS drag bridge (queue=False for instant response)
        nav_bridge.change(
            on_nav_bridge,
            inputs=[state, nav_bridge, inp_feat],
            outputs=[img_display, state],
            queue=False,
        )

        # inject navigation JS (drag + scroll wheel)
        app.load(fn=None, js=_NAV_JS)

    return app


# ── main ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = create_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7861,
        theme=gr.themes.Soft(),
    )
