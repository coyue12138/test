"""OpenCV CPU vs GPU 基准测试（合成输入） / OpenCV CPU vs GPU benchmark (synthetic input).

测试目的 / Purpose:
    （占位）对比常用 OpenCV 单算子与组合流水线在 CPU 与 OpenCL GPU 两个后端的
    单次调用平均耗时，输出毫秒数与加速比。
    (Placeholder) Compare average per-call latency of common OpenCV operators and
    composed pipelines between the CPU and OpenCL backends, reporting ms and speedup.

支持平台 / Platforms:
    （占位）Windows / Linux / macOS，Python 3.8+，opencv-python，numpy；
    GPU 列仅当 OpenCL 可用且成功启用时输出，不可用时彻底跳过对应列。
    (Placeholder) Windows/Linux/macOS, Python 3.8+, opencv-python, numpy.
    The GPU column is emitted only when OpenCL is available and enabled.

已知局限 / Known limitations:
    （占位）输入全部为合成数据，不代表真实负载分布；OpenCL 命令为异步提交，
    GPU 计时以显式同步点收尾；个别算子在部分 OpenCV 构建中缺少 OpenCL 实现，
    失败按行标注，不做静默回退。
    (Placeholder) Synthetic inputs only; OpenCL submits asynchronously so GPU
    timing ends with an explicit sync point; some operators lack OpenCL kernels
    in some builds and are flagged per row instead of silently falling back.

命名规范 / Naming conventions:
    （占位）单算子命名"两位编号_类别_算子名"（编号为固定标签，无连续性含义）；
    类别枚举：色彩转换/几何/滤波/增强/形态学/像素运算/统计/阈值/通道/形状；
    流水线命名 PL_*；注册表为唯一事实源，帮助文本、--list 与筛选一律动态生成。
    (Placeholder) Operators named NN_Category_OpName (fixed labels); pipelines
    named PL_*; registries are the single source of truth for help text, --list
    and filtering, preventing documentation drift.

调用命令示例 / Usage examples:
    python opencv_cpu_gpu_benchmark.py --list
    python opencv_cpu_gpu_benchmark.py --op-filter canny --iterations 100
    python opencv_cpu_gpu_benchmark.py --op-filter 3 --csv out.csv
    python opencv_cpu_gpu_benchmark.py --pipelines-only --skip-inference
    python opencv_cpu_gpu_benchmark.py --threads 4 --inference-target-ms 5
"""

# ==== 2. 线程环境变量预设（必须先于 numpy/cv2 等重库 import）====

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import csv
import logging
import time
from collections import namedtuple

import cv2
import numpy as np


# ==== 3. 第三方日志静默（带兼容降级）====

def _silence_third_party_logs():
    """静默第三方库日志：优先走 OpenCV 日志接口，旧版无此接口则兼容降级跳过。"""
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass
    for logger_name in ("numexpr", "PIL.PngImagePlugin", "matplotlib"):
        logging.getLogger(logger_name).setLevel(logging.ERROR)


_silence_third_party_logs()


# ==== 4. 全局常量 ====

WARMUP_FRAMES = 5
DEFAULT_ITERATIONS = 100
RESOLUTIONS = [
    # (640, 480, "VGA"),
    # (1280, 720, "HD720"),
    (1920, 1080, "HD1080"),
    (2560,1440,"2K"),
    # (3840, 2160, "4K"),
]


# ==== 5. 合成输入生成（CPU 版 + 一次性上传后端版）====

def make_inputs(width, height, seed):
    """生成 CPU 合成输入字典（尺寸先取偶，单一随机数生成器贯穿全程）。

    尺寸处理：实际宽 = width - (width % 2)，实际高 = height - (height % 2)；
    字典只含数组类输入（15 键），取偶后的 w/h 由调用方按同规则自行计算，
    供 (w//2, h//2) 类半尺寸缩放不产生半像素。

    生成内容（单一 rng 顺序抽取，第一帧与第二帧内容相互独立）：
    - 第一帧 bgr（h*w*3 uint8 白噪声）→ 派生 gray / hsv / yuv420(I420) / yuv422(YUY2)
    - 第二帧 bgr2（同 rng 继续抽取）→ 派生 gray2
    - templ：自第一帧 gray 中心裁 64x64 并复制（非视图）
    - map_x/map_y：径向畸变映射表（系数 1e-7，float32，h*w）
    - kernel_5x5：5x5 锐化核整体除以 5；kernel_morph：3x3 矩形结构元
    - bw：第一帧 gray 的 OTSU 二值化（THRESH_BINARY|THRESH_OTSU，只留二值图）
    - lut_table：256 项 uint8 gamma(0.8) 查找表
    - mask_a/mask_b：第一帧 gray 固定阈值(128,255,THRESH_BINARY) 掩码

    设计原则：所有输入（含小体积核/表/掩码）在计时循环外一次性预生成；
    固定 seed 可复现；以 dict 传递，键即语义。
    """
    w = width - (width % 2)
    h = height - (height % 2)

    rng = np.random.default_rng(seed)
    bgr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    bgr2 = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(bgr2, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yuv420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    yuv422 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_YUY2)


    top = max(h // 2 - 32, 0)
    left = max(w // 2 - 32, 0)
    templ = gray[top:top + 64, left:left + 64].copy()

    k = 1e-7
    cx = w / 2.0
    cy = h / 2.0
    dx = np.arange(w, dtype=np.float64)[None, :] - cx
    dy = np.arange(h, dtype=np.float64)[:, None] - cy
    r2 = dx * dx + dy * dy
    scale = 1.0 + k * r2
    map_x = (cx + dx * scale).astype(np.float32)
    map_y = (cy + dy * scale).astype(np.float32)

    kernel_5x5 = np.array([
        [ 0,  0, -1,  0,  0],
        [ 0, -1, -2, -1,  0],
        [-1, -2, 17, -2, -1],
        [ 0, -1, -2, -1,  0],
        [ 0,  0, -1,  0,  0],
    ], dtype=np.float32) / 5.0

    kernel_morph = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    levels = np.arange(256, dtype=np.float64)
    lut_table = np.minimum((levels / 255.0) ** 0.8 * 255.0, 255.0).astype(np.uint8)

    mask_a = cv2.inRange(hsv,
                         np.array([10,60,60],dtype=np.uint8),
                         np.array([35,255,255],dtype=np.uint8))
    _, mask_b = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)

    return {
        "bgr": bgr,
        "gray": gray,
        "hsv": hsv,
        "yuv420": yuv420,
        "yuv422": yuv422,
        "bgr2": bgr2,
        "gray2": gray2,
        "templ": templ,
        "map_x": map_x,
        "map_y": map_y,
        "kernel_5x5": kernel_5x5,
        "kernel_morph": kernel_morph,
        "bw": bw,
        "lut_table": lut_table,
        "mask_a": mask_a,
        "mask_b": mask_b,
    }


def upload_to_gpu(cpu_inputs):
    """一次性把 CPU 输入上传为后端 B 输入（UMat 字典）。

    设计原则：上传发生在计时循环外，只做一次；循环内只消费已上传的数据。
    """
    return {name: cv2.UMat(mat) for name, mat in cpu_inputs.items()}


# ==== 6. 后端同步辅助函数 ====

def sync_gpu_backend(result):
    """后端 B 显式同步：有返回值就逐个 .get()，无返回值则刷整个命令队列。

    OpenCL 命令为异步提交，停表前不同步测到的是提交速度而非真实耗时。
    兼容降级：cv2.ocl.finishQueues 不可用时，用一个极小的 UMat 上传+下载
    触发同一命令队列的队尾同步。
    """
    if result is None:
        try:
            cv2.ocl.finishQueues()
            return
        except Exception:
            pass
        try:
            cv2.UMat(np.zeros((1, 1), dtype=np.uint8)).get()
        except Exception:
            pass
        return
    if isinstance(result, cv2.UMat):
        result.get()
    elif isinstance(result, (list, tuple)):
        for item in result:
            sync_gpu_backend(item)


# ==== 7. 计时模块（两后端独立预热、独立计时）====

def time_cpu(fn, iterations):
    """后端 A（CPU）计时：独立预热（预热排除在统计外），随后掐表取平均毫秒。"""
    for _ in range(WARMUP_FRAMES):
        fn()
    t0 = time.perf_counter()
    for _ in range(iterations):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / max(iterations, 1)


def time_gpu(fn, iterations):
    """后端 B（GPU）计时：独立预热，起表前与停表前各做一次显式同步点。

    设计原则：两后端独立计时；后端 B 计时必须包含显式同步点，否则测的是
    异步提交速度而非真实耗时。
    """
    for _ in range(WARMUP_FRAMES):
        fn()
    sync_gpu_backend(fn())
    t0 = time.perf_counter()
    result = None
    for _ in range(iterations):
        result = fn()
    sync_gpu_backend(result)
    return (time.perf_counter() - t0) * 1000.0 / max(iterations, 1)


def run_operator_test(cpu_fn, gpu_fn, iterations, gpu_available):
    """单算子两后端测试：返回 (cpu_ms, gpu_ms)。

    设计原则：加速后端不可用时 gpu_ms 为 None（无效值），不做静默 fallback。
    """
    cpu_ms = time_cpu(cpu_fn, iterations)
    if gpu_available and gpu_fn is not None:
        gpu_ms = time_gpu(gpu_fn, iterations)
    else:
        gpu_ms = None
    return cpu_ms, gpu_ms


# ==== 8. 可选的“定延迟占位阶段”模块（标定一次、循环内复用）====

def calibrate_inference_size(target_ms, trials=3):
    """标定定延迟占位（推理占位符）的 np.dot 规模（阶梯爬坡法）。

    策略：64 起步；<512 按 ×1.5 递增，之后 +128；封顶 2048（防弱核上
    大 matmul 单次数百 ms 导致标定过久）。每档先 warmup 一次，再测
    trials 次取平均；触顶未达标打印提示。

    口径：np.dot 走 BLAS、模块头部已强制单线程 → 耗时与 --threads 解耦，
    标定一次全局有效；与占位符实跑同一引擎。
    """
    size = 64
    top = 2048
    while True:
        a = np.random.default_rng(1).random((size, size), dtype=np.float32)
        b = np.random.default_rng(2).random((size, size), dtype=np.float32)
        np.dot(a, b)
        t0 = time.perf_counter()
        for _ in range(trials):
            np.dot(a, b)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / trials
        if elapsed_ms >= target_ms:
            return size
        if size >= top:
            print(f"[warn] calibration hit size cap {top}: "
                  f"{elapsed_ms:.2f} ms < target {target_ms} ms on this device")
            return size
        size = min(int(size * 1.5) if size < 512 else size + 128, top)


def make_infer_weights(n):
    """构造占位权重（每条流水线只构造一次；宿主 CPU 上运行，两侧共用）。

    推理占位 = 宿主上的单线程推理引擎（外挂加速器/独立进程的真实模型），
    与被测后端（CPU/GPU 图像处理）无关 → 不分 CPU/GPU 版本。
    """
    rng = np.random.default_rng(7)
    a = rng.random((n, n), dtype=np.float32)
    b = rng.random((n, n), dtype=np.float32)
    return a, b


def make_infer_runner(weights):
    """返回占位纯计算零参闭包（np.dot，跑在宿主 CPU，BLAS 锁单线程）。

    设计原则：静态权重在闭包外构造一次，循环内复用，不计入逐帧计时；
    CPU/GPU 两侧共用同一 runner → 推理延迟恒定，与 --threads 和后端无关；
    GPU 流水线在此之前的交接点下载即"把张量交给宿主推理引擎"。
    """
    a, b = weights

    def _run():
        np.dot(a, b)

    return _run
# ==== 9. M14 流水线注册表（CPU/GPU 工厂成对；注册表为唯一事实源）====

PipelineSpec = namedtuple(
    "PipelineSpec", ["name", "cpu_factory", "gpu_factory", "needs_inference"]
)


def _pl_defect_detection_cpu(ci, w, h, n):
    """PL_Defect_Detection（工业缺陷检测，含推理）CPU 工厂。

    YUV420→BGR → 3x3高斯 → 线性增强(1.2) → 灰度 → Otsu → 与参考灰度帧绝对差
    → 开运算 → 推理占位 → 仿射输出。帧不变量（参考帧/矩阵/占位权重）工厂内构造一次。
    """
    yuv420 = ci["yuv420"]
    ref_gray = ci["gray2"]
    kernel = ci["kernel_morph"]
    affine_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 15.0, 1.0)
    size = int(n) if n else 256
    infer_run = make_infer_runner(make_infer_weights(size))

    def _run():
        bgr = cv2.cvtColor(yuv420, cv2.COLOR_YUV2BGR_I420)
        blur = cv2.GaussianBlur(bgr, (3, 3), 0)
        enhanced = cv2.convertScaleAbs(blur, alpha=1.2, beta=0.0)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        diff = cv2.absdiff(binary, ref_gray)
        opened = cv2.morphologyEx(diff, cv2.MORPH_OPEN, kernel)
        infer_run()
        cv2.warpAffine(opened, affine_m, (w, h), cv2.INTER_LINEAR)

    return _run


def _pl_defect_detection_gpu(ci, gi, w, h, n):
    """PL_Defect_Detection GPU 工厂：全链驻留 GPU；交接点=推理前下载差值图；结尾同步。"""
    gyuv420 = gi["yuv420"]
    gref_gray = gi["gray2"]
    gkernel = gi["kernel_morph"]
    affine_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 15.0, 1.0)
    gaffine = cv2.UMat(affine_m)
    size = int(n) if n else 256
    infer_run = make_infer_runner(make_infer_weights(size))

    def _run():
        bgr = cv2.cvtColor(gyuv420, cv2.COLOR_YUV2BGR_I420)
        blur = cv2.GaussianBlur(bgr, (3, 3), 0)
        enhanced = cv2.convertScaleAbs(blur, alpha=1.2, beta=0.0)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        diff = cv2.absdiff(binary, gref_gray)
        opened = cv2.morphologyEx(diff, cv2.MORPH_OPEN, gkernel)
        opened.get()
        infer_run()
        out = cv2.warpAffine(opened, gaffine, (w, h), cv2.INTER_LINEAR)
        sync_gpu_backend(out)

    return _run


def _pl_geometry_correction_cpu(ci, w, h, n):
    """PL_Geometry_Correction（几何校正+推理前处理，含推理）CPU 工厂。

    YUV420→BGR → 畸变重映射 → 缩小2/3 → 补16边框 → 归一化0-255 → 推理 → 仿射输出。
    """
    yuv420 = ci["yuv420"]
    mapx = ci["map_x"]
    mapy = ci["map_y"]
    affine_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 15.0, 1.0)
    size = int(n) if n else 256
    infer_run = make_infer_runner(make_infer_weights(size))

    def _run():
        bgr = cv2.cvtColor(yuv420, cv2.COLOR_YUV2BGR_I420)
        corrected = cv2.remap(bgr, mapx, mapy, cv2.INTER_LINEAR)
        small = cv2.resize(corrected, (int(w * 2 / 3), int(h * 2 / 3)), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(small, 16, 16, 16, 16, cv2.BORDER_CONSTANT)
        normalized = cv2.normalize(padded, None, 0, 255, cv2.NORM_MINMAX)
        infer_run()
        cv2.warpAffine(normalized, affine_m, (w, h), cv2.INTER_LINEAR)

    return _run


def _pl_geometry_correction_gpu(ci, gi, w, h, n):
    """PL_Geometry_Correction GPU 工厂：交接点=推理前下载；结尾同步。"""
    gyuv420 = gi["yuv420"]
    gmapx = gi["map_x"]
    gmapy = gi["map_y"]
    affine_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 15.0, 1.0)
    gaffine = cv2.UMat(affine_m)
    size = int(n) if n else 256
    infer_run = make_infer_runner(make_infer_weights(size))

    def _run():
        bgr = cv2.cvtColor(gyuv420, cv2.COLOR_YUV2BGR_I420)
        corrected = cv2.remap(bgr, gmapx, gmapy, cv2.INTER_LINEAR)
        small = cv2.resize(corrected, (int(w * 2 / 3), int(h * 2 / 3)), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(small, 16, 16, 16, 16, cv2.BORDER_CONSTANT)
        normalized = cv2.normalize(padded, None, 0, 255, cv2.NORM_MINMAX)
        normalized.get()
        infer_run()
        out = cv2.warpAffine(normalized, gaffine, (w, h), cv2.INTER_LINEAR)
        sync_gpu_backend(out)

    return _run


def _pl_tracking_preprocess_cpu(ci, w, h, n):
    """PL_Tracking_Preprocess（检测/跟踪前处理，含推理）CPU 工厂。

    YUV420→BGR → letterbox 到 640 见方(保比例、114 填充) → 归一化 0-1 浮点 →
    推理占位 → 对原始帧做坐标回投仿射（与前面预处理互为独立开销）。
    letterbox 几何与回投矩阵为帧不变量。
    """
    yuv420 = ci["yuv420"]
    scale = min(640.0 / w, 640.0 / h)
    pad_x = (640 - int(round(w * scale))) / 2.0
    pad_y = (640 - int(round(h * scale))) / 2.0
    letter_m = np.float32([[scale, 0.0, pad_x], [0.0, scale, pad_y]])
    back_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 5.0, 1.0)
    size = int(n) if n else 256
    infer_run = make_infer_runner(make_infer_weights(size))

    def _run():
        bgr = cv2.cvtColor(yuv420, cv2.COLOR_YUV2BGR_I420)
        letter = cv2.warpAffine(
            bgr, letter_m, (640, 640),
            borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114),
        )
        tensor = letter.astype(np.float32) * (1.0 / 255.0)
        infer_run()
        cv2.warpAffine(bgr, back_m, (w, h), cv2.INTER_LINEAR)

    return _run


def _pl_tracking_preprocess_gpu(ci, gi, w, h, n):
    """PL_Tracking_Preprocess GPU 工厂：交接点=推理前下载张量；结尾同步。"""
    gyuv420 = gi["yuv420"]
    scale = min(640.0 / w, 640.0 / h)
    pad_x = (640 - int(round(w * scale))) / 2.0
    pad_y = (640 - int(round(h * scale))) / 2.0
    letter_m = np.float32([[scale, 0.0, pad_x], [0.0, scale, pad_y]])
    back_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 5.0, 1.0)
    gletter_m = cv2.UMat(letter_m)
    gback_m = cv2.UMat(back_m)
    size = int(n) if n else 256
    infer_run = make_infer_runner(make_infer_weights(size))

    def _run():
        bgr = cv2.cvtColor(gyuv420, cv2.COLOR_YUV2BGR_I420)
        letter = cv2.warpAffine(
            bgr, gletter_m, (640, 640),
            borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114),
        )
        tensor = cv2.multiply(letter, 1.0 / 255.0, dtype=cv2.CV_32F)
        tensor.get()
        infer_run()
        out = cv2.warpAffine(bgr, gback_m, (w, h), cv2.INTER_LINEAR)
        sync_gpu_backend(out)

    return _run


def _pl_color_inspection_cpu(ci, w, h, n):
    """PL_Color_Inspection（HSV 颜色一致性检验，无推理）CPU 工厂。

    YUV420→BGR → 5x5高斯 → HSV → 黄绿区间掩码 → 开 → 闭 → 掩码约束色调直方图(36bin)。
    颜色区间为帧不变量。
    """
    yuv420 = ci["yuv420"]
    kernel = ci["kernel_morph"]
    hsv_lo = (20, 50, 50)
    hsv_hi = (60, 255, 255)

    def _run():
        bgr = cv2.cvtColor(yuv420, cv2.COLOR_YUV2BGR_I420)
        blur = cv2.GaussianBlur(bgr, (5, 5), 0)
        hsv_img = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv_img, hsv_lo, hsv_hi)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        cv2.calcHist([hsv_img], [0], closed, [36], [0, 180])

    return _run


def _pl_color_inspection_gpu(ci, gi, w, h, n):
    """PL_Color_Inspection GPU 工厂：交接点=直方图前下载掩码与 HSV；结尾同步。"""
    gyuv420 = gi["yuv420"]
    gkernel = gi["kernel_morph"]
    hsv_lo = (20, 50, 50)
    hsv_hi = (60, 255, 255)

    def _run():
        bgr = cv2.cvtColor(gyuv420, cv2.COLOR_YUV2BGR_I420)
        blur = cv2.GaussianBlur(bgr, (5, 5), 0)
        hsv_img = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv_img, hsv_lo, hsv_hi)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, gkernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, gkernel)
        host_mask = closed.get()
        host_hsv = hsv_img.get()
        cv2.calcHist([host_hsv], [0], host_mask, [36], [0, 180])
        sync_gpu_backend(None)

    return _run


def _pl_ocr_preprocess_cpu(ci, w, h, n):
    """PL_OCR_Preprocess（工业 OCR/条码预处理，无推理）CPU 工厂。

    YUV420→BGR → 灰度 → 3x3高斯 → 自适应高斯二值化(11,2) → 闭运算 → 缩小2/3 → 补16边框。
    """
    yuv420 = ci["yuv420"]
    kernel = ci["kernel_morph"]

    def _run():
        bgr = cv2.cvtColor(yuv420, cv2.COLOR_YUV2BGR_I420)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        binary = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        small = cv2.resize(closed, (int(w * 2 / 3), int(h * 2 / 3)), interpolation=cv2.INTER_LINEAR)
        cv2.copyMakeBorder(small, 16, 16, 16, 16, cv2.BORDER_CONSTANT)

    return _run


def _pl_ocr_preprocess_gpu(ci, gi, w, h, n):
    """PL_OCR_Preprocess GPU 工厂：仅结尾同步。"""
    gyuv420 = gi["yuv420"]
    gkernel = gi["kernel_morph"]

    def _run():
        bgr = cv2.cvtColor(gyuv420, cv2.COLOR_YUV2BGR_I420)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        binary = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, gkernel)
        small = cv2.resize(closed, (int(w * 2 / 3), int(h * 2 / 3)), interpolation=cv2.INTER_LINEAR)
        out = cv2.copyMakeBorder(small, 16, 16, 16, 16, cv2.BORDER_CONSTANT)
        sync_gpu_backend(out)

    return _run


def _pl_motion_detection_cpu(ci, w, h, n):
    """PL_Motion_Detection（帧差运动/异常检测，无推理）CPU 工厂。

    YUV420→BGR → 灰度 → 5x5高斯 → 与预生成灰度帧绝对差 → 阈值25 → 开运算 → 膨胀两次。
    参考帧为帧不变量。
    """
    yuv420 = ci["yuv420"]
    ref_gray = ci["gray2"]
    kernel = ci["kernel_morph"]

    def _run():
        bgr = cv2.cvtColor(yuv420, cv2.COLOR_YUV2BGR_I420)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        diff = cv2.absdiff(blur, ref_gray)
        _, binary = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        temp = cv2.dilate(opened, kernel)
        cv2.dilate(temp, kernel)

    return _run


def _pl_motion_detection_gpu(ci, gi, w, h, n):
    """PL_Motion_Detection GPU 工厂：仅结尾同步。"""
    gyuv420 = gi["yuv420"]
    gref_gray = gi["gray2"]
    gkernel = gi["kernel_morph"]

    def _run():
        bgr = cv2.cvtColor(gyuv420, cv2.COLOR_YUV2BGR_I420)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        diff = cv2.absdiff(blur, gref_gray)
        _, binary = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, gkernel)
        temp = cv2.dilate(opened, gkernel)
        out = cv2.dilate(temp, gkernel)
        sync_gpu_backend(out)

    return _run


def _pl_blob_measurement_cpu(ci, w, h, n):
    """PL_Blob_Measurement（AOI 连通域计数与测量，无推理）CPU 工厂。

    YUV420→BGR → 灰度 → 5x5高斯 → Otsu → 连通域标记统计(8连通)。
    特殊：连通域无 GPU 实现，预期回退示例——与 M9 对照表互相点名。
    """
    yuv420 = ci["yuv420"]

    def _run():
        bgr = cv2.cvtColor(yuv420, cv2.COLOR_YUV2BGR_I420)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        cv2.connectedComponentsWithStats(binary, 8)

    return _run


def _pl_blob_measurement_gpu(ci, gi, w, h, n):
    """PL_Blob_Measurement GPU 工厂。

    链路驻留 GPU；末端连通域无 OpenCL 实现——静默回退 CPU + 搬运税，
    正是保留该流水线要演示的现象（见 M9 对照表）。
    """
    gyuv420 = gi["yuv420"]

    def _run():
        bgr = cv2.cvtColor(gyuv420, cv2.COLOR_YUV2BGR_I420)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        result = cv2.connectedComponentsWithStats(binary, 8)
        sync_gpu_backend(result)

    return _run


def _pl_focus_check_cpu(ci, w, h, n):
    """PL_Focus_Check（对焦/清晰度健康检查，无推理）CPU 工厂。

    YUV420→BGR → 灰度 → 拉普拉斯(CV_32F) → 标准差。
    """
    yuv420 = ci["yuv420"]

    def _run():
        bgr = cv2.cvtColor(yuv420, cv2.COLOR_YUV2BGR_I420)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        cv2.meanStdDev(lap)

    return _run


def _pl_focus_check_gpu(ci, gi, w, h, n):
    """PL_Focus_Check GPU 工厂。

    特殊：标准差走 issue 20542/20565 绕行——下载后 CPU 计算
    （与 T41_stats_mean_std_dev 同源，见 M9 对照表）。
    """
    gyuv420 = gi["yuv420"]

    def _run():
        bgr = cv2.cvtColor(gyuv420, cv2.COLOR_YUV2BGR_I420)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        host = lap.get()
        cv2.meanStdDev(host)
        sync_gpu_backend(None)

    return _run


def _pl_template_alignment_cpu(ci, w, h, n):
    """PL_Template_Alignment（模板对位/夹具校正，无推理）CPU 工厂。

    YUV420→BGR → 灰度 → 归一化相关系数模板匹配 → 最值定位 →
    按匹配偏移构造平移矩阵 → 仿射输出。
    """
    yuv420 = ci["yuv420"]
    templ = ci["templ"]
    left = max(w // 2 - 32, 0)
    top = max(h // 2 - 32, 0)

    def _run():
        bgr = cv2.cvtColor(yuv420, cv2.COLOR_YUV2BGR_I420)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        result = cv2.matchTemplate(gray, templ, cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv2.minMaxLoc(result)
        shift_m = np.float32([
            [1.0, 0.0, float(max_loc[0] - left)],
            [0.0, 1.0, float(max_loc[1] - top)],
        ])
        cv2.warpAffine(bgr, shift_m, (w, h), cv2.INTER_LINEAR)

    return _run


def _pl_template_alignment_gpu(ci, gi, w, h, n):
    """PL_Template_Alignment GPU 工厂：交接点=匹配最值定位（标量读回）；结尾同步。"""
    gyuv420 = gi["yuv420"]
    gtempl = gi["templ"]
    left = max(w // 2 - 32, 0)
    top = max(h // 2 - 32, 0)

    def _run():
        bgr = cv2.cvtColor(gyuv420, cv2.COLOR_YUV2BGR_I420)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        result = cv2.matchTemplate(gray, gtempl, cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv2.minMaxLoc(result)
        shift_m = np.float32([
            [1.0, 0.0, float(max_loc[0] - left)],
            [0.0, 1.0, float(max_loc[1] - top)],
        ])
        out = cv2.warpAffine(bgr, shift_m, (w, h), cv2.INTER_LINEAR)
        sync_gpu_backend(out)

    return _run


PIPELINE_REGISTRY = [
    PipelineSpec("PL_Defect_Detection", _pl_defect_detection_cpu, _pl_defect_detection_gpu, True),
    PipelineSpec("PL_Geometry_Correction", _pl_geometry_correction_cpu, _pl_geometry_correction_gpu, True),
    PipelineSpec("PL_Tracking_Preprocess", _pl_tracking_preprocess_cpu, _pl_tracking_preprocess_gpu, True),
    PipelineSpec("PL_Color_Inspection", _pl_color_inspection_cpu, _pl_color_inspection_gpu, False),
    PipelineSpec("PL_OCR_Preprocess", _pl_ocr_preprocess_cpu, _pl_ocr_preprocess_gpu, False),
    PipelineSpec("PL_Motion_Detection", _pl_motion_detection_cpu, _pl_motion_detection_gpu, False),
    PipelineSpec("PL_Blob_Measurement", _pl_blob_measurement_cpu, _pl_blob_measurement_gpu, False),
    PipelineSpec("PL_Focus_Check", _pl_focus_check_cpu, _pl_focus_check_gpu, False),
    PipelineSpec("PL_Template_Alignment", _pl_template_alignment_cpu, _pl_template_alignment_gpu, False),
]


def build_pipelines(specs, cpu_inputs, gpu_inputs, width, height, infer_size, gpu_available):
    """实例化选中的流水线（每个分辨率每工厂只调用一次）。

    返回 (name, cpu_run, gpu_run, needs_inference)；GPU 不可用时 gpu_run 为 None
    （不 fallback）。needs_inference 仅为注册表元数据，供筛选/编排层使用，
    流水线自身不感知全局配置。
    """
    built = []
    for spec in specs:
        cpu_run = spec.cpu_factory(cpu_inputs, width, height, infer_size)
        gpu_run = None
        if gpu_available:
            gpu_run = spec.gpu_factory(cpu_inputs, gpu_inputs, width, height, infer_size)
        built.append((spec.name, cpu_run, gpu_run, spec.needs_inference))
    return built


# ==== 10. M13 单算子注册表（名称规范：两位编号_类别_算子名）====

OperatorEntry = namedtuple("OperatorEntry", ["name", "category", "cpu_fn", "gpu_fn"])


def _operator_table(cpu_inputs, gpu_inputs, width, height, gpu_available):
    """单算子注册表（唯一事实源，M13）：--list、--help、筛选均由此动态生成。

    类别枚举（中文 → 命名 token）：色彩转换=color 几何=geometry 滤波=filter
    增强=enhance 形态学=morph 像素运算=arith 统计=stats 阈值=threshold
    通道=channel 形状=shape；编号仅为固定标签，无连续性含义。

    规则：
    - 纯数据构建：不计时、不同步、不打印；所有参数构建期固化。
    - CPU 可调用体只引用 M2 预生成输入；GPU 可调用体只引用 M3 已上传对象
      （核/结构元等小对象用已上传版本，避免每次调用隐式转换污染计时）。
    - 需预拆分的输入（T26 通道合并）在构建期完成拆分与上传。
    - GPU 不可用时 GPU 可调用体缺席（None），不引用未定义名字。
    - 特殊项（与 M9 对照表互相点名）：
      T41_stats_mean_std_dev —— issue 20542/20565：GPU 侧先下载、再 CPU 计算；
      T42/T43 —— 无 OpenCL 实现：保留用于演示静默回退 + 搬运税。
    """
    bgr = cpu_inputs["bgr"]
    bgr2 = cpu_inputs["bgr2"]
    gray = cpu_inputs["gray"]
    hsv = cpu_inputs["hsv"]
    yuv420 = cpu_inputs["yuv420"]
    yuv422 = cpu_inputs["yuv422"]
    templ = cpu_inputs["templ"]
    mapx = cpu_inputs["map_x"]
    mapy = cpu_inputs["map_y"]
    kernel_sharp = cpu_inputs["kernel_5x5"]
    kernel_morph = cpu_inputs["kernel_morph"]
    lut_table = cpu_inputs["lut_table"]
    mask_a = cpu_inputs["mask_a"]
    mask_b = cpu_inputs["mask_b"]
    bw = cpu_inputs["bw"]

    affine_m = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), 15.0, 1.0)
    affine_m[0, 2] += 50
    affine_m[1, 2] += 30
    src_quad = np.float32([
        [width * 0.05, height * 0.05],
        [width * 0.95, height * 0.05],
        [width * 0.95, height * 0.95],
        [width * 0.05, height * 0.95],
    ])
    dst_quad = np.float32([
        [0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1],
    ])
    persp_m = cv2.getPerspectiveTransform(src_quad, dst_quad)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    hsv_lo = (10, 80, 80)
    hsv_hi = (30, 255, 255)
    channels = cv2.split(bgr)

    if gpu_available:
        gbgr = gpu_inputs["bgr"]
        gbgr2 = gpu_inputs["bgr2"]
        ggray = gpu_inputs["gray"]
        ghsv = gpu_inputs["hsv"]
        gyuv420 = gpu_inputs["yuv420"]
        gyuv422 = gpu_inputs["yuv422"]
        gtempl = gpu_inputs["templ"]
        gmapx = gpu_inputs["map_x"]
        gmapy = gpu_inputs["map_y"]
        gkernel_sharp = gpu_inputs["kernel_5x5"]
        gkernel_morph = gpu_inputs["kernel_morph"]
        glut = gpu_inputs["lut_table"]
        gmask_a = gpu_inputs["mask_a"]
        gmask_b = gpu_inputs["mask_b"]
        gbw = gpu_inputs["bw"]
        gaffine = cv2.UMat(affine_m)
        gpersp = cv2.UMat(persp_m)
        gchannels = [cv2.UMat(chan) for chan in channels]
    else:
        gbgr = gbgr2 = ggray = ghsv = None
        gyuv420 = gyuv422 = gtempl = None
        gmapx = gmapy = None
        gkernel_sharp = gkernel_morph = glut = None
        gmask_a = gmask_b = gbw = gaffine = gpersp = None
        gchannels = None

    def gpu(fn):
        return fn if gpu_available else None

    def cpu_sobel_xy():
        sx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
        return cv2.add(sx, sy)

    def gpu_sobel_xy():
        sx = cv2.Sobel(ggray, cv2.CV_16S, 1, 0, ksize=3)
        sy = cv2.Sobel(ggray, cv2.CV_16S, 0, 1, ksize=3)
        return cv2.add(sx, sy)

    def cpu_mean_std():
        return cv2.meanStdDev(gray)

    def gpu_mean_std():
        host = ggray.get()
        return cv2.meanStdDev(host)

    def cpu_ccomp():
        return cv2.connectedComponentsWithStats(bw, 8)

    def gpu_ccomp():
        return cv2.connectedComponentsWithStats(gbw, 8)

    def cpu_contours():
        return cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]

    def gpu_contours():
        return cv2.findContours(gbw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]

    entries = []

    def add(name, category, cpu_fn, gpu_fn):
        entries.append(OperatorEntry(name, category, cpu_fn, gpu_fn))
    '''
    色彩转化算子
    '''
    add("T01_color_yuv420_to_bgr", "color",
        lambda: cv2.cvtColor(yuv420, cv2.COLOR_YUV2BGR_I420),
        gpu(lambda: cv2.cvtColor(gyuv420, cv2.COLOR_YUV2BGR_I420)))
    add("T02_color_yuv422_to_bgr", "color",
        lambda: cv2.cvtColor(yuv422, cv2.COLOR_YUV2BGR_YUY2),
        gpu(lambda: cv2.cvtColor(gyuv422, cv2.COLOR_YUV2BGR_YUY2)))
    add("T27_color_bgr_to_hsv", "color",
        lambda: cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV),
        gpu(lambda: cv2.cvtColor(gbgr, cv2.COLOR_BGR2HSV)))
    add("T28_color_bgr_to_gray", "color",
        lambda: cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
        gpu(lambda: cv2.cvtColor(gbgr, cv2.COLOR_BGR2GRAY)))
    '''
    几何变换
    '''
    add("T05_geometry_rotate90cw", "geometry",
        lambda: cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE),
        gpu(lambda: cv2.rotate(gbgr, cv2.ROTATE_90_CLOCKWISE)))
    add("T06_geometry_flip_horizontal", "geometry",
        lambda: cv2.flip(bgr, 1),
        gpu(lambda: cv2.flip(gbgr, 1)))
    add("T07_geometry_warp_affine", "geometry",
        lambda: cv2.warpAffine(bgr, affine_m, (width, height), cv2.INTER_LINEAR),
        gpu(lambda: cv2.warpAffine(gbgr, gaffine, (width, height), cv2.INTER_LINEAR)))
    add("T08_geometry_warp_perspective", "geometry",
        lambda: cv2.warpPerspective(bgr, persp_m, (width, height), cv2.INTER_LINEAR),
        gpu(lambda: cv2.warpPerspective(gbgr, gpersp, (width, height), cv2.INTER_LINEAR)))
    add("T09_geometry_resize_two_thirds", "geometry",
        lambda: cv2.resize(bgr, (int(width * 2 / 3), int(height * 2 / 3)), interpolation=cv2.INTER_LINEAR),
        gpu(lambda: cv2.resize(gbgr, (int(width * 2 / 3), int(height * 2 / 3)), interpolation=cv2.INTER_LINEAR)))
    add("T23_geometry_copy_make_border", "geometry",
        lambda: cv2.copyMakeBorder(bgr, 16, 16, 16, 16, cv2.BORDER_CONSTANT),
        gpu(lambda: cv2.copyMakeBorder(gbgr, 16, 16, 16, 16, cv2.BORDER_CONSTANT)))
    add("T24_geometry_remap_distortion", "geometry",
        lambda: cv2.remap(bgr, mapx, mapy, cv2.INTER_LINEAR),
        gpu(lambda: cv2.remap(gbgr, gmapx, gmapy, cv2.INTER_LINEAR)))
    '''
    滤波
    '''
    add("T10_filter_gaussian_blur_3x3", "filter",
        lambda: cv2.GaussianBlur(bgr, (3, 3), 0),
        gpu(lambda: cv2.GaussianBlur(gbgr, (3, 3), 0)))
    add("T11_filter_gaussian_blur_15x15", "filter",
        lambda: cv2.GaussianBlur(bgr, (15, 15), 0),
        gpu(lambda: cv2.GaussianBlur(gbgr, (15, 15), 0)))
    add("T12_filter_median_blur_5x5", "filter",
        lambda: cv2.medianBlur(bgr, 5),
        gpu(lambda: cv2.medianBlur(gbgr, 5)))
    add("T13_filter_bilateral", "filter",
        lambda: cv2.bilateralFilter(bgr, 9, 75, 75),
        gpu(lambda: cv2.bilateralFilter(gbgr, 9, 75, 75)))
    add("T14_filter_sobel_xy", "filter", cpu_sobel_xy, gpu(gpu_sobel_xy))
    add("T15_filter_sharpen_5x5", "filter",
        lambda: cv2.filter2D(bgr, -1, kernel_sharp),
        gpu(lambda: cv2.filter2D(gbgr, -1, gkernel_sharp)))
    add("T30_filter_canny", "filter",
        lambda: cv2.Canny(gray, 50, 150),
        gpu(lambda: cv2.Canny(ggray, 50, 150)))
    add("T34_filter_blur_3x3", "filter",
        lambda: cv2.blur(bgr, (3, 3)),
        gpu(lambda: cv2.blur(gbgr, (3, 3))))
    add("T35_filter_laplacian", "filter",
        lambda: cv2.Laplacian(gray, cv2.CV_16S, ksize=3),
        gpu(lambda: cv2.Laplacian(ggray, cv2.CV_16S, ksize=3)))
    '''
    增强
    '''
    add("T36_enhance_equalize_hist", "enhance",
        lambda: cv2.equalizeHist(gray),
        gpu(lambda: cv2.equalizeHist(ggray)))
    add("T37_enhance_clahe", "enhance",
        lambda: clahe.apply(gray),
        gpu(lambda: clahe.apply(ggray)))
    '''
    形态学
    '''
    add("T16_morph_erode", "morph",
        lambda: cv2.erode(bgr, kernel_morph),
        gpu(lambda: cv2.erode(gbgr, gkernel_morph)))
    add("T17_morph_dilate", "morph",
        lambda: cv2.dilate(bgr, kernel_morph),
        gpu(lambda: cv2.dilate(gbgr, gkernel_morph)))
    add("T18_morph_open", "morph",
        lambda: cv2.morphologyEx(bgr, cv2.MORPH_OPEN, kernel_morph),
        gpu(lambda: cv2.morphologyEx(gbgr, cv2.MORPH_OPEN, gkernel_morph)))
    add("T31_morph_close", "morph",
        lambda: cv2.morphologyEx(bgr, cv2.MORPH_CLOSE, kernel_morph),
        gpu(lambda: cv2.morphologyEx(gbgr, cv2.MORPH_CLOSE, gkernel_morph)))
    '''
    像素运算
    '''
    add("T03_arith_normalize", "arith",
        lambda: cv2.normalize(bgr, None, 0, 255, cv2.NORM_MINMAX),
        gpu(lambda: cv2.normalize(gbgr, None, 0, 255, cv2.NORM_MINMAX)))
    add("T19_arith_convert_scale_abs", "arith",
        lambda: cv2.convertScaleAbs(bgr, alpha=1.2, beta=30.0),
        gpu(lambda: cv2.convertScaleAbs(gbgr, alpha=1.2, beta=30.0)))
    add("T20_arith_absdiff_two_frames", "arith",
        lambda: cv2.absdiff(bgr, bgr2),
        gpu(lambda: cv2.absdiff(gbgr, gbgr2)))
    add("T29_arith_in_range_hsv", "arith",
        lambda: cv2.inRange(hsv, hsv_lo, hsv_hi),
        gpu(lambda: cv2.inRange(ghsv, hsv_lo, hsv_hi)))
    add("T33_arith_add_weighted", "arith",
        lambda: cv2.addWeighted(bgr, 0.7, bgr2, 0.3, 0.0),
        gpu(lambda: cv2.addWeighted(gbgr, 0.7, gbgr2, 0.3, 0.0)))
    add("T38_arith_lut_gamma", "arith",
        lambda: cv2.LUT(gray, lut_table),
        gpu(lambda: cv2.LUT(ggray, glut)))
    add("T39_arith_mask_and", "arith",
        lambda: cv2.bitwise_and(mask_a, mask_b),
        gpu(lambda: cv2.bitwise_and(gmask_a, gmask_b)))
    '''
    统计
    '''
    add("T04_stats_calc_hist", "stats",
        lambda: cv2.calcHist([gray], [0], None, [256], [0, 256]),
        gpu(lambda: cv2.calcHist([ggray], [0], None, [256], [0, 256])))
    add("T32_stats_match_template", "stats",
        lambda: cv2.matchTemplate(gray, templ, cv2.TM_CCOEFF_NORMED),
        gpu(lambda: cv2.matchTemplate(ggray, gtempl, cv2.TM_CCOEFF_NORMED)))
    add("T40_stats_min_max_loc", "stats",
        lambda: cv2.minMaxLoc(gray),
        gpu(lambda: cv2.minMaxLoc(ggray)))
    add("T41_stats_mean_std_dev", "stats", cpu_mean_std, gpu(gpu_mean_std))
    '''
    阈值
    '''
    add("T21_threshold_otsu", "threshold",
        lambda: cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU),
        gpu(lambda: cv2.threshold(ggray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)))
    add("T22_threshold_adaptive_gaussian", "threshold",
        lambda: cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2),
        gpu(lambda: cv2.adaptiveThreshold(ggray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)))
    '''
    通道
    '''
    add("T25_channel_split", "channel",
        lambda: cv2.split(bgr),
        gpu(lambda: cv2.split(gbgr)))
    add("T26_channel_merge", "channel",
        lambda: cv2.merge(channels),
        gpu(lambda: cv2.merge(gchannels)))
    '''
    形状
    '''
    add("T42_shape_connected_components", "shape", cpu_ccomp, gpu(gpu_ccomp))
    add("T43_shape_find_contours", "shape", cpu_contours, gpu(gpu_contours))

    return entries


def build_operators(cpu_inputs, gpu_inputs, width, height, gpu_available):
    """构建全部单算子，返回 (名称, 类别, cpu_fn, gpu_fn) 列表。"""
    return _operator_table(cpu_inputs, gpu_inputs, width, height, gpu_available)

# ==== 10b. 第二批算子注册表（T44~T81，共31个新增）====

def _new_operator_table(cpu_inputs, gpu_inputs, width, height, gpu_available):
    """新增算子注册表（第二批），与 _operator_table 平级、设计原则一致。

    类别：arith(12) / logic(4) / stats(2) / morph(2) / mat(4) / geometry(1) / contour(6) / region(2)
    共 33 个条目（编号有跳跃，固定标签无连续性含义）。

    规则（与第一批完全一致）：
    - 纯数据构建：不计时、不同步、不打印；所有参数构建期固化。
    - CPU 可调用体只引用 M2 预生成输入；GPU 可调用体只引用已上传的 UMat。
    - GPU 不可用时 GPU 可调用体缺席（None），不引用未定义名字。
    - 轮廓/区域特征为标量读回算子（输出是数字/元组而非图像），
      CPU 和 GPU 两侧共用同一 CPU 代码路径（与 T41_stats_mean_std_dev 同类）。
    """
    bgr = cpu_inputs["bgr"]
    bgr2 = cpu_inputs["bgr2"]
    gray = cpu_inputs["gray"]
    gray2 = cpu_inputs["gray2"]
    mask_a = cpu_inputs["mask_a"]
    mask_b = cpu_inputs["mask_b"]
    bw = cpu_inputs["bw"]

    gray_f32 = gray.astype(np.float32) / 255.0

    kernel_ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    mat_a = np.random.default_rng(11).random((512, 512), dtype=np.float32)
    mat_b = np.random.default_rng(12).random((512, 512), dtype=np.float32)

    contours_prep, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    biggest = (max(contours_prep, key=cv2.contourArea)
               if contours_prep else np.zeros((3, 1, 2), np.int32))

    lut_sin = np.round(
        np.sin(np.arange(256) / 255.0 * 2 * np.pi) * 127 + 128
    ).clip(0, 255).astype(np.uint8)
    lut_cos = np.round(
        np.cos(np.arange(256) / 255.0 * 2 * np.pi) * 127 + 128
    ).clip(0, 255).astype(np.uint8)

    if gpu_available:
        gbgr = gpu_inputs["bgr"]
        gbgr2 = gpu_inputs["bgr2"]
        ggray = gpu_inputs["gray"]
        ggray2 = gpu_inputs["gray2"]
        gmask_a = gpu_inputs["mask_a"]
        gmask_b = gpu_inputs["mask_b"]
        ggray_f32 = cv2.UMat(gray_f32)
        gkernel_ellipse = cv2.UMat(kernel_ellipse)
        gmat_a = cv2.UMat(mat_a)
        gmat_b = cv2.UMat(mat_b)
        glut_sin = cv2.UMat(lut_sin)
        glut_cos = cv2.UMat(lut_cos)
    else:
        gbgr = gbgr2 = ggray = ggray2 = None
        gmask_a = gmask_b = ggray_f32 = None
        gkernel_ellipse = None
        gmat_a = gmat_b = None
        glut_sin = glut_cos = None

    def gpu(fn):
        return fn if gpu_available else None

    def cpu_contour_len():
        return cv2.arcLength(biggest, True)

    def cpu_contour_area():
        m = cv2.moments(biggest)
        return m["m00"], m["m10"] / max(m["m00"], 1), m["m01"] / max(m["m00"], 1)

    def cpu_contour_circle():
        return cv2.minEnclosingCircle(biggest)

    def cpu_contour_rotrect():
        return cv2.minAreaRect(biggest)

    def cpu_contour_ellipse():
        return cv2.fitEllipse(biggest) if len(biggest) >= 5 else None

    def cpu_contour_smooth():
        return cv2.approxPolyDP(biggest, 3.0, True)

    def cpu_region_roundness():
        area = cv2.contourArea(biggest)
        peri = cv2.arcLength(biggest, True)
        return 4 * np.pi * area / (peri * peri) if peri > 0 else 0

    def cpu_region_convexity():
        hull = cv2.convexHull(biggest)
        return cv2.contourArea(biggest) / max(cv2.contourArea(hull), 1)

    entries = []

    def add(name, category, cpu_fn, gpu_fn):
        entries.append(OperatorEntry(name, category, cpu_fn, gpu_fn))

    add("T44_arith_add",     "arith",
        lambda: cv2.add(bgr, bgr2),
        gpu(lambda: cv2.add(gbgr, gbgr2)))
    add("T45_arith_subtract", "arith",
        lambda: cv2.subtract(bgr, bgr2),
        gpu(lambda: cv2.subtract(gbgr, gbgr2)))
    add("T46_arith_multiply", "arith",
        lambda: cv2.multiply(bgr, bgr2, scale=1 / 255.0),
        gpu(lambda: cv2.multiply(gbgr, gbgr2, scale=1 / 255.0)))
    add("T47_arith_divide",  "arith",
        lambda: cv2.divide(bgr, bgr2, scale=255.0),
        gpu(lambda: cv2.divide(gbgr, gbgr2, scale=255.0)))
    add("T48_arith_sqrt",    "arith",
        lambda: cv2.sqrt(gray_f32),
        gpu(lambda: cv2.sqrt(ggray_f32)))
    add("T49_arith_abs",     "arith",
        lambda: cv2.absdiff(bgr, bgr2),
        gpu(lambda: cv2.absdiff(gbgr, gbgr2)))
    add("T50_arith_max",     "arith",
        lambda: cv2.max(bgr, bgr2),
        gpu(lambda: cv2.max(gbgr, gbgr2)))
    add("T51_arith_min",     "arith",
        lambda: cv2.min(bgr, bgr2),
        gpu(lambda: cv2.min(gbgr, gbgr2)))
    add("T52_arith_log",     "arith",
        lambda: cv2.log(gray_f32),
        gpu(lambda: cv2.log(ggray_f32)))
    add("T53_arith_exp",     "arith",
        lambda: cv2.exp(gray_f32),
        gpu(lambda: cv2.exp(ggray_f32)))
    add("T54_arith_sin_lut", "arith",
        lambda: cv2.LUT(gray, lut_sin),
        gpu(lambda: cv2.LUT(ggray, glut_sin)))
    add("T55_arith_cos_lut", "arith",
        lambda: cv2.LUT(gray, lut_cos),
        gpu(lambda: cv2.LUT(ggray, glut_cos)))

    add("T56_logic_xor",     "logic",
        lambda: cv2.bitwise_xor(mask_a, mask_b),
        gpu(lambda: cv2.bitwise_xor(gmask_a, gmask_b)))
    add("T57_logic_or",      "logic",
        lambda: cv2.bitwise_or(mask_a, mask_b),
        gpu(lambda: cv2.bitwise_or(gmask_a, gmask_b)))
    add("T58_logic_not",     "logic",
        lambda: cv2.bitwise_not(gray),
        gpu(lambda: cv2.bitwise_not(ggray)))
    add("T59_logic_compare_gt", "logic",
        lambda: cv2.compare(gray, gray2, cv2.CMP_GT),
        gpu(lambda: cv2.compare(ggray, ggray2, cv2.CMP_GT)))

    add("T60_stats_sum",     "stats",
        lambda: cv2.sumElems(gray),
        gpu(lambda: cv2.sumElems(ggray)))
    add("T61_stats_mean",    "stats",
        lambda: cv2.mean(gray),
        gpu(lambda: cv2.mean(ggray)))

    add("T62_morph_dilate_circle", "morph",
        lambda: cv2.dilate(gray, kernel_ellipse),
        gpu(lambda: cv2.dilate(ggray, gkernel_ellipse)))
    add("T63_morph_erode_circle",  "morph",
        lambda: cv2.erode(gray, kernel_ellipse),
        gpu(lambda: cv2.erode(ggray, gkernel_ellipse)))

    add("T64_mat_gemm",      "mat",
        lambda: cv2.gemm(mat_a, mat_b, 1.0, None, 0.0),
        gpu(lambda: cv2.gemm(gmat_a, gmat_b, 1.0, None, 0.0)))
    add("T65_mat_transpose", "mat",
        lambda: cv2.transpose(gray),
        gpu(lambda: cv2.transpose(ggray)))
    add("T66_mat_invert",    "mat",
        lambda: cv2.invert(mat_a)[1],
        gpu(lambda: cv2.invert(gmat_a)[1]))
    add("T67_mat_determinant", "mat",
        lambda: cv2.determinant(mat_a),
        gpu(lambda: cv2.determinant(gmat_a)))

    add("T68_geom_crop_center_quarter", "geometry",
        lambda: gray[height // 4:height * 3 // 4, width // 4:width * 3 // 4],
        gpu(lambda: cv2.UMat(gray[height // 4:height * 3 // 4, width // 4:width * 3 // 4])))

    add("T70_contour_length",      "contour", cpu_contour_len,     gpu(cpu_contour_len))
    add("T71_contour_areacenter",  "contour", cpu_contour_area,    gpu(cpu_contour_area))
    add("T72_contour_circle",      "contour", cpu_contour_circle,  gpu(cpu_contour_circle))
    add("T73_contour_rotrect",     "contour", cpu_contour_rotrect, gpu(cpu_contour_rotrect))
    add("T74_contour_ellipse_fit",  "contour", cpu_contour_ellipse, gpu(cpu_contour_ellipse))
    add("T75_contour_smooth",      "contour", cpu_contour_smooth,  gpu(cpu_contour_smooth))

    add("T78_region_roundness",    "region",  cpu_region_roundness, gpu(cpu_region_roundness))
    add("T81_region_convexity",    "region",  cpu_region_convexity, gpu(cpu_region_convexity))

    return entries


def build_all_operators(cpu_inputs, gpu_inputs, width, height, gpu_available):
    """构建全部算子（第一批 + 第二批），返回合并列表。

    设计原则：两表平级独立、按序拼接——第一批 T01~T43 保持不变，
    第二批 T44~T81 追加在后。编号跳跃无含义。
    """
    first = _operator_table(cpu_inputs, gpu_inputs, width, height, gpu_available)
    second = _new_operator_table(cpu_inputs, gpu_inputs, width, height, gpu_available)
    return first + second
# ==== 11. 测试筛选与列举（按类别/编号/子串筛选；--list；--help epilog 动态生成）====
def match_entry(pattern, name, category, index):
    """单条筛选规则：空串全过；纯数字按 1 基编号；否则名称/类别子串（不区分大小写）。"""
    if not pattern:
        return True
    token = pattern.strip().lower()
    if token.isdigit():
        return index == int(token)
    if token == "new":
        return index > 43
    if token == "old":
        return index <= 43
    return token in name.lower() or token in category.lower()


def select_operators(operators, op_filter):
    """按类别/编号/子串筛选单算子（编号与 --list 展示一致，1 基）。"""
    selected = []
    for index, entry in enumerate(operators, start=1):
        if match_entry(op_filter, entry.name, entry.category, index):
            selected.append(entry)
    return selected


def filter_pipelines(registry, pipeline_filter, skip_inference):
    """按编号/子串筛选流水线注册表（流水线无类别字段，子串匹配名称）。

    skip_inference 可整体剔除含推理占位的条目；注册表无需任何图像数据即可消费。
    """
    selected = []
    for index, spec in enumerate(registry, start=1):
        if not match_entry(pipeline_filter, spec.name, "", index):
            continue
        if skip_inference and spec.needs_inference:
            continue
        selected.append(spec)
    return selected


def list_test_items():
    """列出所有可选测试项（只打印，不运行）。

    设计原则：内容一律从注册表动态生成，防止文档漂移。
    """
    dummy_inputs = make_inputs(4, 4, 42)
    entries = build_all_operators(dummy_inputs, {}, 4, 4, False)
    print("single operators (--op-filter INDEX|SUBSTR|CATEGORY):")
    for index, entry in enumerate(entries, start=1):
        print(f"  [{index:2d}] {entry.name:<36} ({entry.category})")
    print("pipelines (--pipeline-filter INDEX|SUBSTR, --skip-inference):")
    for index, spec in enumerate(PIPELINE_REGISTRY, start=1):
        tag = "  [needs inference]" if spec.needs_inference else ""
        print(f"  [{index:2d}] {spec.name}{tag}")
    print("resolutions (fixed):")
    for width, height, res_name in RESOLUTIONS:
        print(f"  {res_name} ({width}x{height})")


def build_help_epilog():
    """动态生成 --help 的 epilog（算子/流水线/类别清单与用法示例）。

    设计原则：从注册表动态生成，防止文档漂移。
    """
    dummy_inputs = make_inputs(4, 4, 42)
    entries = build_all_operators(dummy_inputs, {}, 4, 4, False)
    op_categories = sorted({entry.category for entry in entries})
    pipeline_names = ", ".join(spec.name for spec in PIPELINE_REGISTRY)
    lines = [
        "filters:",
        "  --op-filter / --pipeline-filter accept a 1-based index (as shown by --list),",
        "  or a case-insensitive substring matched against name and category.",
        f"  operator categories : {', '.join(op_categories)}",
        f"  pipelines           : {pipeline_names}",
        "",
        "common commands:",
        "  %(prog)s --list",
        "  %(prog)s --op-filter 3 --iterations 100",
        "  %(prog)s --op-filter geometry --csv out.csv",
        "  %(prog)s --pipelines-only --skip-inference",
    ]
    return "\n".join(lines)


# ==== 12. 已知缺陷/回退备注表（M9） + 表格输出与 CSV 导出 ====

KNOWN_QUIRKS = {
    "T21_threshold_otsu": "returns (retval, dst) tuple; the full call is timed",
    "T24_geometry_remap_distortion": "maps from input dict (UMat on GPU); some builds lack an OpenCL kernel",
    "T41_stats_mean_std_dev": "bypasses issue 20542/20565: gpu side downloads first, computes on CPU (see PL_Focus_Check)",
    "T42_shape_connected_components": "no OpenCL kernel: silent CPU fallback + transfer tax (see PL_Blob_Measurement)",
    "T43_shape_find_contours": "no OpenCL kernel: silent CPU fallback + transfer tax",
    "PL_Blob_Measurement": "ends with T42_shape_connected_components: silent CPU fallback + transfer tax",
    "PL_Focus_Check": "std dev bypasses issue 20542/20565: download then CPU compute (see T41_stats_mean_std_dev)",
    "PL_Defect_Detection": "contains the fixed-delay inference placeholder; downloads diff image before it",
    "PL_Geometry_Correction": "contains the fixed-delay inference placeholder; downloads normalized frame before it",
    "PL_Tracking_Preprocess": "contains the fixed-delay inference placeholder; downloads tensor before it",
}


def print_result_row(name, res_name, cpu_ms, gpu_ms, gpu_available, col_widths, results):
    """打印一行结果并追加进结果列表。

    col_widths = (name_w, res_w, num_w, speed_w)：按内容分列宽，避免单一
    大宽度导致整行溢出终端。

    设计原则：已知的后端缺陷/回退行为直接标注在结果表行内（而非只写在文件头）；
    GPU 不可用时彻底跳过对应列，不做静默 fallback。
    """
    name_w, res_w, num_w, speed_w = col_widths

    def fmt(value):
        if isinstance(value, (int, float)):
            return f"{value:.3f}"
        return "-"

    speedup_text = "-"
    speedup_value = ""
    if gpu_available and gpu_ms is not None and cpu_ms:
        speedup_value = round(cpu_ms / gpu_ms, 3)
        speedup_text = f"{speedup_value:.2f}x"

    note_parts = []
    if not gpu_available:
        note_parts.append("gpu unavailable")
    quirk = KNOWN_QUIRKS.get(name, "")
    if quirk:
        note_parts.append(quirk)
    note = "; ".join(note_parts)

    line = f"{name:<{name_w}}{res_name:<{res_w}}{fmt(cpu_ms):<{num_w}}"
    if gpu_available:
        line += f"{fmt(gpu_ms):<{num_w}}{speedup_text:<{speed_w}}"
    if note:
        line = f"{line}| {note}"
    print(line)

    results.append([
        name,
        res_name,
        round(float(cpu_ms), 3) if cpu_ms is not None else "",
        round(float(gpu_ms), 3) if gpu_ms is not None else "",
        speedup_value,
        note,
    ])

def export_results_csv(path, results):
    """导出结果 CSV：UTF-8 编码，newline='' 避免 Windows 下多出空行。"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["operation", "resolution", "cpu_ms", "gpu_ms", "speedup", "note"]
        )
        writer.writerows(results)


# ==== 13. 环境探测与初始化 ====

def detect_opencl():
    """探测并尝试启用 OpenCL，返回 GPU 是否可用。

    设计原则：探测失败/不可用即返回 False，调用方据此彻底跳过 GPU 列，
    不做任何静默 fallback 到 CPU。
    """
    try:
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(True)
            return bool(cv2.ocl.useOpenCL())
    except Exception:
        pass
    return False


def initialize_cpu_threads(threads):
    """设置 OpenCV CPU 线程数（0 表示 OpenCV 默认）。"""
    if threads > 0:
        cv2.setNumThreads(threads)
    else:
        cv2.setNumThreads(cv2.getNumberOfCPUs())


# ==== 14. CLI 参数解析 ====

def parse_args():
    """解析命令行参数；--help 的 epilog 由注册表动态生成。"""
    parser = argparse.ArgumentParser(
        description="OpenCV CPU vs GPU Benchmark (synthetic input)",
        epilog=build_help_epilog(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--list", dest="list_only", action="store_true",
                        help="list all selectable test items and exit")
    parser.add_argument("--threads", type=int, default=0,
                        help="OpenCV CPU thread count (0 = OpenCV default)")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS,
                        help="timing iterations per test item")
    parser.add_argument("--inference-target-ms", type=float, default=10.0,
                        help="target duration in ms of the inference placeholder")
    parser.add_argument("--ops-only", action="store_true",
                        help="run single operators only")
    parser.add_argument("--pipelines-only", action="store_true",
                        help="run pipelines only")
    parser.add_argument("--pipeline-filter", default="",
                        help="index / substring filter on pipelines")
    parser.add_argument("--skip-inference", action="store_true",
                        help="skip pipelines that need the inference placeholder")
    parser.add_argument("--op-filter", default="",
                        help="index / substring / category filter on operators")
    parser.add_argument("--csv", dest="csv_path", default="",
                        help="export results to a CSV file")
    return parser.parse_args()


# ==== 15. main()：总体编排 ====
def main():
    """总体编排：解析 → 初始化 → 筛选 → 标定 → 逐分辨率计时 → 汇总 → 导出。"""
    args = parse_args()

    if args.list_only:
        list_test_items()
        return

    initialize_cpu_threads(args.threads)

    print("=" * 70)
    print("OpenCV CPU vs GPU Benchmark (synthetic input)")
    print(
        f"threads: {args.threads} | iterations: {args.iterations} | "
        f"warmup: {WARMUP_FRAMES} frames (not counted) | "
        f"inference target: {args.inference_target_ms} ms"
    )
    print("=" * 70)

    gpu_available = detect_opencl()

    run_ops = not args.pipelines_only
    run_pipelines = not args.ops_only

    if run_pipelines:
        selected_specs = filter_pipelines(
            PIPELINE_REGISTRY, args.pipeline_filter, args.skip_inference
        )
    else:
        selected_specs = []

    infer_size = None
    if run_pipelines and any(spec.needs_inference for spec in selected_specs):
        infer_size = calibrate_inference_size(args.inference_target_ms)

    dummy_inputs = make_inputs(4, 4, 42)
    all_names = [entry.name for entry in build_all_operators(dummy_inputs, {}, 4, 4, False)]
    all_names += [spec.name for spec in PIPELINE_REGISTRY]
    name_w = max(len(n) for n in all_names) + 2
    col_widths = (name_w, 8, 11, 9)
    if gpu_available:
        columns = ("Operation", "Res", "CPU(ms)", "GPU(ms)", "Speedup")
    else:
        columns = ("Operation", "Res", "CPU(ms)")
    header = f"{columns[0]:<{name_w}}{columns[1]:<8}{columns[2]:<11}"
    if gpu_available:
        header += f"{columns[3]:<11}{columns[4]:<9}"
    eq_sep = "=" * len(header)
    dash_sep = "-" * len(header)

    results = []

    for width, height, res_name in RESOLUTIONS:
        cpu_inputs = make_inputs(width, height, 42)
        w = width - (width % 2)
        h = height - (height % 2)

        if gpu_available:
            gpu_inputs = upload_to_gpu(cpu_inputs)
        else:
            gpu_inputs = {}

        print()
        print(eq_sep)
        print(header)
        print(eq_sep)
        print(f"[{res_name} | {w}x{h}]")
        print(dash_sep)

        ops_ran = False
        if run_ops:
            entries = build_all_operators(
                cpu_inputs, gpu_inputs, w, h, gpu_available
            )
            entries = select_operators(entries, args.op_filter)
            for entry in entries:
                try:
                    cpu_ms, gpu_ms = run_operator_test(
                        entry.cpu_fn, entry.gpu_fn, args.iterations, gpu_available
                    )
                    print_result_row(
                        entry.name, res_name, cpu_ms, gpu_ms,
                        gpu_available, col_widths, results,
                    )
                    ops_ran = True
                except Exception as exc:
                    print(f"[error] {entry.name} @ {res_name}: {exc}")

        if run_pipelines and selected_specs:
            if ops_ran:
                print(dash_sep)
            pipelines = build_pipelines(
                selected_specs, cpu_inputs, gpu_inputs,
                w, h, infer_size, gpu_available,
            )
            for name, cpu_fn, gpu_fn, needs_inference in pipelines:
                try:
                    cpu_ms = time_cpu(cpu_fn, args.iterations)
                    if gpu_available and gpu_fn is not None:
                        gpu_ms = time_gpu(gpu_fn, args.iterations)
                    else:
                        gpu_ms = None
                    print_result_row(
                        name, res_name, cpu_ms, gpu_ms,
                        gpu_available, col_widths, results,
                    )
                except Exception as exc:
                    print(f"[error] {name} @ {res_name}: {exc}")

    print()
    print(eq_sep)
    if gpu_available:
        print("OpenCL: enabled")
    else:
        print("OpenCL: unavailable (GPU tests skipped)")
    print(f"threads: {args.threads}")
    print(eq_sep)

    if args.csv_path:
        export_results_csv(args.csv_path, results)
        print(f"CSV exported: {args.csv_path}")


if __name__ == "__main__":
    main()