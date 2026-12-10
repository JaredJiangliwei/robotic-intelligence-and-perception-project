#!/usr/bin/env python3
"""stop sign / 红绿灯识别与录像节点。

每一帧从相机取图：COCO 权重检测 stop sign（类 11），微调权重定位交通灯。
只在交通灯检测框内用 HSV 判断灯色。
结果通过下面 5 个回调输出：

    on_stop_sign(conf, box)   看到 stop sign
    on_sign_gone()            stop sign 离开画面
    on_red(ratio)             红灯亮
    on_green(ratio)           绿灯亮
    on_light_gone()           灯不见了

要接运动控制（发 /cmd_vel、让车停/走），就在这 5 个方法里加代码，识别部分不用改。

用法：
    source ~/.bashrc                  # 需要 ROS_DOMAIN_ID=23
    python3 traffic_guard.py          # 自动录像到 recordings/，Ctrl+C 停止并保存
    python3 traffic_guard.py --verbose   # 定期打印检测摘要
    python3 traffic_guard.py --frames 300   # 跑够 300 帧自动退出
    python3 traffic_guard.py --record detection.mp4 --frames 300
    python3 traffic_guard.py --selftest     # 颜色分类器 + 逻辑自测，不用相机
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "yolo11n.pt"
LIGHT_MODEL_PATH = HERE / "yolo11n_traffic_light.pt"
LIGHT_CONF = 0.50
EVENT_LOG = HERE / "traffic_events.log"

STOP_SIGN_ID = 11

# HSV 颜色判定阈值，用于 YOLO 检出的灯框。
RED_RANGES = ((0, 10), (170, 180))
GREEN_RANGE = (40, 90)
MIN_RATIO = 0.0005        # 红/绿像素占输入区域的比例低于此值不算“灯亮”
MIN_AREA = 120            # 红/绿区域最小像素数，滤掉噪点
DOMINANCE = 1.5           # 必须比另一种颜色多 1.5 倍
KERNEL3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

MAX_PERIOD = 0.10         # 秒


def classify_light(img, min_ratio=MIN_RATIO, min_area=MIN_AREA):
    """在整幅画面里判断红灯还是绿灯。返回 (color, red_ratio, green_ratio)。"""
    if img is None or img.size == 0:
        return None, 0.0, 0.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    red_mask = np.zeros(h.shape, dtype=np.uint8)
    for lo, hi in RED_RANGES:
        red_mask |= cv2.inRange(h, lo, hi)
    red_mask = cv2.bitwise_and(red_mask, cv2.inRange(s, 110, 255))
    red_mask = cv2.bitwise_and(red_mask, cv2.inRange(v, 90, 255))
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, KERNEL3)

    green_mask = cv2.inRange(h, GREEN_RANGE[0], GREEN_RANGE[1])
    green_mask = cv2.bitwise_and(green_mask, cv2.inRange(s, 80, 255))
    green_mask = cv2.bitwise_and(green_mask, cv2.inRange(v, 80, 255))
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, KERNEL3)

    total = float(h.size)
    red_px = cv2.countNonZero(red_mask)
    green_px = cv2.countNonZero(green_mask)
    r = red_px / total
    g = green_px / total

    if r >= min_ratio and red_px >= min_area and r >= g * DOMINANCE:
        return "red", r, g
    if g >= min_ratio and green_px >= min_area and g >= r * DOMINANCE:
        return "green", r, g
    return None, r, g


def _ts():
    return time.strftime("%H:%M:%S")


class SignWatcher(Node):
    def __init__(self, args):
        try:
            from ultralytics import YOLO
        except ModuleNotFoundError as exc:
            if exc.name != "ultralytics":
                raise
            raise SystemExit(
                f"{sys.executable} 无法导入 ultralytics。请用 ./run_guard.sh 启动，"
                "并确认当前 Python 环境可访问已安装的 ultralytics。"
            ) from None

        super().__init__("traffic_guard")
        self.args = args
        self.bridge = CvBridge()
        self.model = YOLO(str(MODEL_PATH))
        self.light_model = YOLO(str(LIGHT_MODEL_PATH))

        self.phase = "go"            # go / red / sign，只用于去抖和打印
        self.sign_miss = 0
        self.red_hits = 0
        self.green_hits = 0
        self.last_light = None
        self.last_img_ts = time.time()
        self.frames = 0
        self.fps = 0.0
        self.t0 = time.time()
        self._t_last = time.time()
        self._t_acc = 0.0
        self._n_acc = 0
        self._last_proc = 0.0
        self.last_beat = time.time()
        self.count_sign = 0
        self.count_red = 0
        self.count_green = 0
        self.video = None
        self.record_start = None
        self.recorded_frames = 0
        self.previous_frame = None
        self.recorded_detections = {"red": 0, "green": 0, "unknown": 0}

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(Image, args.image_topic, self.on_image, qos)
        self.state_pub = self.create_publisher(String, "/traffic_guard/state", 10)
        self.create_timer(0.5, self.heartbeat)

        print(f"[node  ] 相机话题 {args.image_topic}")
        print(f"[node  ] 权重 {MODEL_PATH.name}  imgsz={args.imgsz}  conf={args.conf}")
        print(f"[node  ] 交通灯权重 {LIGHT_MODEL_PATH.name}  conf={LIGHT_CONF:.2f}")
        print("[node  ] 只识别并打印，不发布任何运动指令")
        print("[watch ] Ctrl+C 退出", flush=True)

    # ---------- 识别 ----------
    def on_image(self, msg):
        self.last_img_ts = time.time()
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self.frames += 1
        now = time.time()
        self._t_acc += now - self._t_last
        self._t_last = now
        self._n_acc += 1
        if self._t_acc >= 1.0:
            self.fps = self._n_acc / self._t_acc
            self._t_acc = 0.0
            self._n_acc = 0

        # 限速：相机来 30 帧也只算 --process-fps 帧，给别人腾 CPU
        if self.args.process_fps > 0 and now - self._last_proc < 1.0 / self.args.process_fps - 0.002:
            return
        self._last_proc = now

        res = self.model.predict(frame, imgsz=self.args.imgsz, conf=self.args.conf,
                                 classes=[STOP_SIGN_ID],
                                 device="cpu", verbose=False)[0]

        sign_conf, sign_box = 0.0, None
        for box in res.boxes:
            conf = float(box.conf)
            if conf > sign_conf:
                sign_conf = conf
                sign_box = tuple(int(v) for v in box.xyxy[0])

        light_color, r_ratio, g_ratio, light_box, light_conf = self.detect_light(frame)
        if light_color == "red":
            light_ratio = r_ratio
        elif light_color == "green":
            light_ratio = g_ratio
        else:
            light_ratio = 0.0

        self.update(sign_conf, sign_box, light_color, light_ratio)
        if self.args.record:
            self.record_frame(frame, time.monotonic(), light_box, light_conf, light_color,
                              sign_box, sign_conf)

        if self.args.verbose and self.frames % 15 == 0:
            print(f"    [see] {frame.shape[1]}x{frame.shape[0]} sign={sign_conf:.2f} "
                  f"light={light_color} r={r_ratio:.4f} g={g_ratio:.4f} phase={self.phase}",
                  flush=True)

    def detect_light(self, frame):
        result = self.light_model.predict(
            frame, imgsz=self.args.imgsz, conf=LIGHT_CONF, max_det=1,
            device="cpu", verbose=False)[0]
        if not len(result.boxes):
            return None, 0.0, 0.0, None, 0.0
        x1, y1, x2, y2 = (int(value) for value in result.boxes.xyxy[0])
        color, red, green = classify_light(
            frame[y1:y2, x1:x2], self.args.min_ratio, self.args.min_area)
        return color, red, green, (x1, y1, x2, y2), float(result.boxes.conf[0])

    def record_frame(self, frame, now, light_box, light_conf, light_color, sign_box, sign_conf):
        fps = 10
        height, width = frame.shape[:2]
        if self.video is None:
            self.video = cv2.VideoWriter(
                str(self.args.record), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not self.video.isOpened():
                raise OSError(f"无法创建录像 {self.args.record}")
            self.record_start = now
            print(f"[record] 开始录制 {self.args.record}", flush=True)

        annotated = frame.copy()
        cv2.rectangle(annotated, (0, 0), (width, 28), (20, 20, 20), cv2.FILLED)
        status = light_color.upper() if light_color else ("UNKNOWN" if light_box else "NO DETECTION")
        cv2.putText(annotated, f"RealSense | Fine-tuned YOLO11n | {status}",
                    (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        if light_box:
            self.recorded_detections[light_color or "unknown"] += 1
            x1, y1, x2, y2 = light_box
            color = {"red": (70, 70, 255), "green": (80, 235, 80)}.get(
                light_color, (0, 225, 255))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, f"traffic_light {light_conf:.2f}", (x1, max(45, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        if sign_box and sign_conf >= self.args.sign_conf:
            x1, y1, x2, y2 = sign_box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 175, 65), 2)
            cv2.putText(annotated, f"stop sign {sign_conf:.2f}", (x1, max(45, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 175, 65), 2, cv2.LINE_AA)

        # 用上一帧填补推理间隔，保持录像按实际经过的时间播放。
        slot = round((now - self.record_start) * fps)
        while self.recorded_frames < slot:
            self.video.write(self.previous_frame)
            self.recorded_frames += 1
        if self.recorded_frames == slot:
            self.video.write(annotated)
            self.recorded_frames += 1
        self.previous_frame = annotated

    def update(self, sign_conf, sign_box, light_color, light_ratio):
        if light_color:
            self.last_light = light_color

        # 1) stop sign：看到就报，连续消失 release_sign 帧算离开
        if sign_conf >= self.args.sign_conf:
            self.sign_miss = 0
            if self.phase != "sign":
                self.phase = "sign"
                self.count_sign += 1
                self.on_stop_sign(sign_conf, sign_box)
        else:
            if self.phase == "sign":
                self.sign_miss += 1
                if self.sign_miss >= self.args.release_sign:
                    # 牌子走了：如果刚才红灯还亮着，就不算“可以走”
                    self.phase = "red" if self.last_light == "red" else "go"
                    self.sign_miss = 0
                    self.on_sign_gone()

        if self.phase == "sign":
            self.red_hits = self.green_hits = 0
            return

        # 2) 红绿灯去抖
        if light_color == "red":
            self.red_hits += 1
            self.green_hits = 0
        elif light_color == "green":
            self.green_hits += 1
            self.red_hits = 0
        else:
            self.red_hits = max(self.red_hits - 1, 0)
            self.green_hits = max(self.green_hits - 1, 0)

        if self.phase == "red":
            if self.green_hits >= self.args.confirm_color:
                self.phase = "go"
                self.count_green += 1
                self.on_green(light_ratio)
        else:
            if self.red_hits >= self.args.confirm_color:
                self.phase = "red"
                self.count_red += 1
                self.on_red(light_ratio)

    # ---------- 输出接口：以后要接运动控制就改这里 ----------
    def on_stop_sign(self, conf, box):
        where = ""
        if box:
            x1, y1, x2, y2 = box
            where = f"  位置=({x1},{y1})-({x2},{y2})  尺寸={x2 - x1}x{y2 - y1}"
        self.emit(f"检测到 STOP SIGN  conf={conf:.2f}{where}")

    def on_sign_gone(self):
        tail = "红灯仍亮，继续停" if self.phase == "red" else "恢复通行"
        self.emit(f"STOP SIGN 离开视野（{tail}）")

    def on_red(self, ratio):
        self.emit(f"红灯亮  红色占比={ratio:.2%}")

    def on_green(self, ratio):
        self.emit(f"绿灯亮  绿色占比={ratio:.2%}")

    def on_light_gone(self):
        self.emit(f"红绿灯超出视野（最后看到的是 {self.last_light}）")

    def emit(self, text):
        line = f"[{_ts()}] {text}"
        print(line, flush=True)
        try:
            with open(EVENT_LOG, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{text}\n")
        except OSError:
            pass
        msg = String()
        msg.data = f"event={text} phase={self.phase}"
        self.state_pub.publish(msg)

    # ---------- 心跳 ----------
    def heartbeat(self):
        gap = time.time() - self.last_img_ts
        if gap > 3.0:
            if time.time() - self.last_beat > 10.0:
                self.last_beat = time.time()
                print(f"[warn ] {gap:.1f}s 没收到图像，检查相机节点是否在跑", flush=True)
            return
        if time.time() - self.last_beat >= 10.0:
            self.last_beat = time.time()
            counts = f"牌子 {self.count_sign} 次 / 红灯 {self.count_red} 次 / 绿灯 {self.count_green} 次"
            print(f"[idle ] [{_ts()}] 未检测到目标，运行中 {self.frames} 帧 "
                  f"{self.fps:.1f} FPS  累计：{counts}", flush=True)


def test_classify():
    ok = 0
    checks = []
    img = np.zeros((120, 120, 3), dtype=np.uint8)
    cv2.circle(img, (60, 40), 40, (0, 0, 255), -1)
    checks.append(("纯红圆", classify_light(img)[0], "red"))

    img = np.zeros((120, 120, 3), dtype=np.uint8)
    cv2.circle(img, (60, 40), 40, (0, 255, 0), -1)
    checks.append(("纯绿圆", classify_light(img)[0], "green"))

    img = np.zeros((120, 120, 3), dtype=np.uint8)
    cv2.circle(img, (60, 40), 25, (0, 0, 255), -1)
    cv2.circle(img, (60, 85), 25, (20, 20, 20), -1)
    checks.append(("红亮绿灭", classify_light(img)[0], "red"))

    img = np.zeros((120, 120, 3), dtype=np.uint8)
    cv2.circle(img, (60, 40), 25, (5, 5, 5), -1)
    cv2.circle(img, (60, 85), 25, (0, 255, 0), -1)
    checks.append(("红灭绿亮", classify_light(img)[0], "green"))

    img = np.zeros((120, 120, 3), dtype=np.uint8)
    checks.append(("全黑", classify_light(img)[0], None))

    # 颜色分类器自测包含小面积目标（640x480 里半径 12 的红点）。
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.circle(img, (320, 200), 12, (0, 0, 255), -1)
    checks.append(("远处小红灯", classify_light(img)[0], "red"))

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.circle(img, (320, 200), 12, (0, 255, 0), -1)
    checks.append(("远处小绿灯", classify_light(img)[0], "green"))

    # 红绿面积相等时谁都不占 1.5 倍优势，应该判不出来
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.circle(img, (200, 240), 20, (0, 0, 255), -1)
    cv2.circle(img, (440, 240), 20, (0, 255, 0), -1)
    checks.append(("红绿等量", classify_light(img)[0], None))

    # 噪点：一两个红像素不应触发
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[100:103, 100:103] = (0, 0, 255)
    checks.append(("3x3 红噪点", classify_light(img)[0], None))

    for name, got, want in checks:
        good = got == want
        ok += good
        print(f"{'OK  ' if good else 'FAIL'} {name:<8} -> {got!r} 期望 {want!r}")
    return ok == len(checks)


def test_logic():
    global EVENT_LOG
    import shutil
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="guard_selftest_"))
    EVENT_LOG = tmp / "events.log"

    args = argparse.Namespace(
        image_topic="/_selftest/image", conf=0.35, sign_conf=0.4, imgsz=640,
        process_fps=0.0, confirm_color=4, release_sign=3,
        min_ratio=MIN_RATIO, min_area=MIN_AREA,
        verbose=False, frames=0, selftest=True)

    rclpy.init()
    node = SignWatcher(args)
    results = []

    def feed(n, sign, color):
        for _ in range(n):
            node.update(sign, (0, 0, 10, 10) if sign else None, color, 0.2)

    def check(name, cond):
        results.append(bool(cond))
        print(f"{'OK  ' if cond else 'FAIL'} {name}")

    feed(3, 0.0, "red")
    check("红灯 3 帧：还没到确认帧数", node.phase == "go")
    feed(1, 0.0, "red")
    check("红灯第 4 帧：进入红灯状态", node.phase == "red")
    feed(4, 0.0, "green")
    check("绿灯 4 帧：回到可通行", node.phase == "go")

    feed(1, 0.9, None)
    check("看到 stop sign：立刻进入牌子状态", node.phase == "sign")
    feed(2, 0.0, "green")
    check("牌子刚离开 2 帧：仍算在视野内", node.phase == "sign")
    feed(1, 0.0, "green")
    check("牌子离开 3 帧：恢复可通行", node.phase == "go")

    feed(4, 0.0, "red")
    feed(1, 0.9, None)
    check("红灯时看到 stop sign：牌子优先", node.phase == "sign")
    feed(3, 0.0, None)
    check("牌子走了但最后看到的是红灯：保持红灯状态", node.phase == "red")

    node.destroy_node()
    rclpy.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n逻辑自测：{sum(results)}/{len(results)} 通过")
    return all(results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-topic", default="/camera/camera/color/image_raw")
    ap.add_argument("--conf", type=float, default=0.35, help="YOLO 基础置信度（只作用于 stop sign）")
    ap.add_argument("--sign-conf", type=float, default=0.4, help="判定 stop sign 的阈值")
    ap.add_argument("--min-ratio", type=float, default=MIN_RATIO,
                    help="红/绿像素占灯框的最小比例，低于此值不算灯亮")
    ap.add_argument("--min-area", type=int, default=MIN_AREA,
                    help="红/绿区域最小像素数，滤掉噪点")
    ap.add_argument("--process-fps", type=float, default=0.0,
                    help="每秒最多处理几帧，0 表示不限制；机器被别人占用时设 3~5 省 CPU")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--confirm-color", type=int, default=4, help="连续几帧确认红/绿")
    ap.add_argument("--release-sign", type=int, default=3, help="牌子连续消失几帧算离开")
    ap.add_argument("--frames", type=int, default=0, help="跑够多少帧自动退出，0 表示一直跑")
    recording = ap.add_mutually_exclusive_group()
    recording.add_argument("--record", type=Path, help="指定录像的 MP4 路径")
    recording.add_argument("--no-record", action="store_true", help="关闭录像，例如测量推理性能")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="不接相机，测颜色分类和逻辑")
    args = ap.parse_args()
    if args.record and (args.record.suffix.lower() != ".mp4" or args.record.exists()):
        ap.error("--record 需要尚不存在的 .mp4 路径")

    for model_path in (MODEL_PATH, LIGHT_MODEL_PATH):
        if not model_path.is_file():
            raise SystemExit(f"找不到权重 {model_path}")

    if args.selftest:
        ok_color = test_classify()
        ok_logic = test_logic()
        raise SystemExit(0 if (ok_color and ok_logic) else 1)

    if args.record is None and not args.no_record:
        directory = HERE / "recordings"
        directory.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
        args.record = directory / f"robot_detection_{timestamp}.mp4"

    rclpy.init()
    node = SignWatcher(args)

    def watch():
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=MAX_PERIOD)
            if args.frames and node.frames >= args.frames:
                break

    try:
        watch()
    except KeyboardInterrupt:
        pass
    finally:
        if node.video is not None:
            node.video.release()
            print(f"[record] {node.recorded_frames} 视频帧，检测统计 {node.recorded_detections}")
        print(f"\n[exit ] 共处理 {node.frames} 帧，"
              f"牌子 {node.count_sign} 次 / 红灯 {node.count_red} 次 / 绿灯 {node.count_green} 次")
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
