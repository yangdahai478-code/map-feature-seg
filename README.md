# 高尔夫球场要素分割工具

在卫星图上半自动 / 手动标注高尔夫球场要素（果岭、沙坑、球道、T台、水域等），一键导出符合命名规范的 KML 文件。

## 支持两种模式

| 模式 | 说明 | 依赖 |
|------|------|------|
| **手动描边** | 逐点点击勾画多边形/线条 | 仅核心依赖 |
| **SAM 自动分割** | 点击要素中心，SAM 自动生成精确轮廓 | 需 PyTorch + SAM |

---

## 安装

### 1. 创建 Python 虚拟环境（推荐）

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. 安装核心依赖

```bash
pip install -r requirements.txt
```

### 3.（可选）安装 SAM 自动分割

#### 3a. 安装 PyTorch

```bash
# CPU（无 NVIDIA 显卡）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# CUDA 12.1（有 NVIDIA 显卡）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

#### 3b. 安装 segment-anything

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
```

#### 3c. 下载 SAM 模型权重

将权重文件放到项目根目录：

| 模型 | 大小 | 下载链接 |
|------|------|----------|
| **vit_b** | 375 MB | https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth |
| vit_l | 1.2 GB | https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth |
| vit_h| 2.4 GB | https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth |

### 4.（可选）安装 GeoTIFF 支持

```bash
pip install rasterio
```

---

## 使用

```bash
python app.py
```

浏览器打开 `http://127.0.0.1:7860`。

### 操作流程

1. **加载卫星图**：上传 GeoTIFF（自动提取坐标）或 PNG/JPEG（手动输入四角经纬度）
2. **输入球场名称** 和 **球洞代码**（如 O1, O2 …）
3. **选择要素类型**（果岭 G / 沙坑 B / 球道 F / T台 T / 水域 W / 球洞范围 O / 球场范围 A / IP线 I）
4. **在图上点击**：
   - SAM 模式：点击要素区域，自动生成轮廓；可追加点微调
   - 手动模式：逐点勾画多边形或线段
5. 点击 **确认** 保存当前要素
6. 重复 3-5 标注所有要素
7. 点击 **导出全部 KML** 下载压缩包

### KML 命名规范

| 要素 | 文件名格式 | 示例 |
|------|-----------|------|
| 球场范围 | `球场名_A` | `AndalusiaRiverside_A.kml` |
| 球洞范围 | `球场名_球洞_O` | `AndalusiaRiverside_O1_O.kml` |
| 球洞T台 | `球场名_球洞_T` | `AndalusiaRiverside_O1_T.kml` |
| IP点/线 | `球场名_球洞_I` | `AndalusiaRiverside_O1_I.kml` |
| 球道范围 | `球场名_球洞_F序号` | `AndalusiaRiverside_O1_F1.kml` |
| 果岭范围 | `球场名_球洞_G序号` | `AndalusiaRiverside_O1_G1.kml` |
| 沙坑 | `球场名_球洞_B序号` | `AndalusiaRiverside_O1_B1.kml` |
| 水域 | `球场名_球洞_W序号` | `AndalusiaRiverside_O1_W1.kml` |
