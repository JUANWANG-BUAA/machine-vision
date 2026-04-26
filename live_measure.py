"""
实时测距脚本 — 显示 PnP 距离 + 线性回归校正值

模式:
  GUI 模式（默认）: cv2.imshow 实时画面 + 叠加文字。s=保存, q/ESC=退出
  Headless 模式（--headless）: 终端输出，无图形窗口。适合树莓派无屏幕/SSH 场景。

Headless 模式命令（直接键入，无需回车）:
  数字 / .    输入距离（米），回车确认 → 更新标签真值距离
  s / 回车    保存当前帧
  q          退出

数据集采集示例:
  python live_measure.py --headless --camera 1 --collect 0.50
  移动标签到不同距离 → 键入距离值 + 回车 → s 保存 → 重复
  产出 data/real_distance/d050_000.jpg, d050_001.jpg, d100_000.jpg ...

  采集完成后评估:
  python eval_real_distance.py --profile camera_profiles/cam_1920x1080.json
"""
import argparse
import json
import os
import select
import sys
import termios
import threading
import time

import cv2
import numpy as np

from camera_profile import CameraProfile
from config import get_config
from vision.camera import UndistortCache, open_camera
from vision.detector import create_detector, detect_tag
from vision.pnp import solve_pose_stable


# ---------------------------------------------------------------------------
# Headless 模式的 stdin 非阻塞读取（raw 模式 + 后台线程）
# ---------------------------------------------------------------------------
_stdin_fd = sys.stdin.fileno()
_stdin_old_attrs = None
_stdin_buf = ""


def _stdin_raw_on():
    """切换到 raw 模式：单字符读取，无缓冲，无回显。"""
    global _stdin_old_attrs
    try:
        _stdin_old_attrs = termios.tcgetattr(_stdin_fd)
        new = termios.tcgetattr(_stdin_fd)
        new[3] = new[3] & ~(termios.ICANON | termios.ECHO)  # lflags: 关规范模式 + 关回显
        new[6][termios.VMIN] = 0   # 非阻塞 read
        new[6][termios.VTIME] = 0
        termios.tcsetattr(_stdin_fd, termios.TCSANOW, new)
    except termios.error:
        pass


def _stdin_raw_off():
    """恢复终端原始设置。"""
    global _stdin_old_attrs
    if _stdin_old_attrs is not None:
        try:
            termios.tcsetattr(_stdin_fd, termios.TCSADRAIN, _stdin_old_attrs)
        except termios.error:
            pass
        _stdin_old_attrs = None


def _read_key():
    """非阻塞读单字符。有字符返回 str，无字符返回 None。"""
    try:
        if select.select([sys.stdin], [], [], 0)[0]:
            c = sys.stdin.read(1)
            return c if c else None
    except (OSError, ValueError):
        pass
    return None


class _CommandQueue:
    """线程安全命令队列。stdin 后台线程 → 主循环。"""

    def __init__(self):
        self._q = []
        self._lock = threading.Lock()

    def put(self, cmd):
        with self._lock:
            self._q.append(cmd)

    def get(self):
        with self._lock:
            if self._q:
                return self._q.pop(0)
            return None


# ---------------------------------------------------------------------------
# GUI 叠加（保持原有行为不变）
# ---------------------------------------------------------------------------
def draw_overlay(img, raw_dist, corrected_dist, tag_id, fps, has_tag,
                 using_regression, method_str):
    display = img.copy()
    if has_tag:
        lines = [
            f"Tag ID: {tag_id}",
            f"PnP raw    : {raw_dist:.3f} m",
        ]
        if using_regression:
            lines.append(f"Corrected  : {corrected_dist:.3f} m")
        lines.append(f"FPS: {fps:.1f}  [{method_str}]")
        lines.append("s=save  q=quit")
        color = (40, 220, 40)
    else:
        lines = ["No AprilTag detected", f"FPS: {fps:.1f}  [{method_str}]", "q=quit"]
        color = (40, 40, 220)

    x, y = 14, 28
    for i, line in enumerate(lines):
        cv2.putText(display, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(display, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    color if i == 0 else (255, 255, 255), 2, cv2.LINE_AA)
        y += 30
    return display


# ---------------------------------------------------------------------------
# 原地刷新终端行
# ---------------------------------------------------------------------------
def _status_line(text):
    """\r 回到行首 + 清到行尾 + 写新文本（不换行）。"""
    sys.stdout.write(f"\r\033[K{text}")
    sys.stdout.flush()


def _info_line(text):
    """打印一行信息（先清当前状态行，再换行打印，避免残留）。"""
    sys.stdout.write(f"\r\033[K{text}\n")
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Real-time AprilTag distance measurement")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--profile", default="camera_profiles/cam_1920x1080.json")
    parser.add_argument("--config", default=None)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--regression", default="data/results/real_distance/linear_regression.json",
                        help="regression coefs JSON; 'none' to disable")
    parser.add_argument("--save-dir", default="data/real_measure")
    parser.add_argument("--raw-detect", action="store_true",
                        help="detect on raw distorted frames")
    # Headless / dataset 模式
    parser.add_argument("--headless", action="store_true",
                        help="terminal-only mode: no GUI windows, status to stdout")
    parser.add_argument("--collect", type=float, default=None, metavar="DISTANCE",
                        help="dataset collection mode: set initial tag distance (m), "
                             "save frames with dXXX_NNN.jpg naming for eval_real_distance.py")
    parser.add_argument("--status-interval", type=float, default=0.1,
                        help="min seconds between status line updates (headless mode, default 0.2)")
    args = parser.parse_args()

    cfg = get_config(args.config)

    # --- 相机标定文件加载，支持 fallback ---
    profile = None
    if os.path.exists(args.profile):
        profile = CameraProfile.load(args.profile)
        cfg._raw["camera_profile"] = args.profile
    else:
        _info_line(f"[WARN] Profile not found: {args.profile}")
        _info_line(f"[WARN] Falling back to embedded camera params from pipeline_config.json")
        cfg._raw["camera_profile"] = None
        # 构造一个 fallback profile（无畸变）
        from camera_profile import CameraProfile as CP
        profile = CP(
            name="embedded_fallback",
            K=np.array([[cfg.camera.fx, 0, cfg.camera.cx],
                        [0, cfg.camera.fy, cfg.camera.cy],
                        [0, 0, 1]], dtype=np.float64),
            dist_coeffs=np.zeros(5, dtype=np.float64),
            image_width=cfg.camera.image_width,
            image_height=cfg.camera.image_height,
            reprojection_error_px=0.0,
            calibration_target={},
        )

    # --- 平台检测 ---
    machine = os.uname().machine
    is_arm = machine.startswith("arm") or machine.startswith("aarch64")
    if is_arm:
        _info_line(f"[INFO] ARM platform detected ({machine}).")

    # --- 回归校正 ---
    use_regression = False
    slope, intercept = 1.0, 0.0
    if args.regression.lower() != "none":
        try:
            with open(args.regression) as f:
                reg = json.load(f)
            slope = reg["slope"]
            intercept = reg["intercept_m"]
            use_regression = True
            _info_line(f"Regression: corrected = (measured - {intercept:.4f}) / {slope:.4f}")
        except (FileNotFoundError, KeyError) as e:
            _info_line(f"Warning: {e}, running without correction")

    # --- 摄像头 ---
    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")

    os.makedirs(args.save_dir, exist_ok=True)
    detector = create_detector(cfg, refine_subpix=True)
    tag_size = cfg.tag.size
    undistorter = UndistortCache(alpha=1.0)

    saved = 0
    last_time = time.time()
    last_status = 0.0
    fps = 0.0
    method_str = "raw+dist" if args.raw_detect else "undistorted"

    # --- headless 模式初始化 ---
    headless = args.headless or (args.collect is not None)
    current_distance = args.collect  # None = not in collect mode; float = current tag distance
    collect_mode = current_distance is not None

    if headless:
        # 清空 stdin 残留，避免残留字符被当作命令
        while select.select([sys.stdin], [], [], 0)[0]:
            try:
                sys.stdin.read(1)
            except (OSError, ValueError):
                break
        _stdin_raw_on()
        cmd_queue = _CommandQueue()

        def _stdin_loop():
            global _stdin_buf
            while True:
                c = _read_key()
                if c is None:
                    time.sleep(0.02)
                    continue
                if c in ("\x03", "\x04"):          # Ctrl+C / Ctrl+D
                    if _stdin_buf:
                        cmd_queue.put(("distance", _stdin_buf))
                        _stdin_buf = ""
                    cmd_queue.put(("quit",))
                    return
                if c in ("\r", "\n"):               # Enter
                    if _stdin_buf:
                        cmd_queue.put(("distance", _stdin_buf))
                        _stdin_buf = ""
                    elif collect_mode:
                        cmd_queue.put(("save",))
                elif c.lower() == "q":
                    if _stdin_buf:
                        cmd_queue.put(("distance", _stdin_buf))
                        _stdin_buf = ""
                    cmd_queue.put(("quit",))
                    return
                elif c.lower() == "s":
                    if _stdin_buf:
                        cmd_queue.put(("distance", _stdin_buf))
                        _stdin_buf = ""
                    cmd_queue.put(("save",))
                elif c in "0123456789.":
                    _stdin_buf += c
                elif c in ("\x7f", "\x08"):         # Backspace / DEL
                    _stdin_buf = _stdin_buf[:-1]

        stdin_thread = threading.Thread(target=_stdin_loop, daemon=True)
        stdin_thread.start()

        _info_line(f"Camera  : {args.camera}  {args.width}x{args.height}  [{method_str}]")
        _info_line(f"Tag     : {cfg.tag.family_name}  size={tag_size:.3f}m")
        _info_line(f"Save dir: {args.save_dir}")
        if collect_mode:
            _info_line(f"Collect : starting distance = {current_distance:.3f}m")
        _info_line("Commands : <number>.Enter=set distance | s/Enter=save | q=quit | Ctrl+C=exit")
        _info_line("─" * 50)

    # --- 主循环 ---
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            now = time.time()
            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            h, w = frame.shape[:2]
            raw_K = profile.get_scaled_K(w, h)
            dc = profile.dist_coeffs

            if args.raw_detect:
                proc = frame
                K = raw_K
                dist_coeffs = dc
            else:
                proc, K = undistorter.apply(frame, raw_K, dc)
                dist_coeffs = None

            corners, ids = detect_tag(proc, detector=detector, config=cfg)

            raw_dist = corrected_dist = None
            tag_id = None

            if ids is not None and len(ids) > 0:
                tag_id = int(ids[0][0])
                pnp_flag = cfg.algorithms.algorithms.get("pnp", {}).get("flags", "IPPE_SQUARE")
                pnp_result = solve_pose_stable(corners, K, tag_size,
                                               dist_coeffs=dist_coeffs,
                                               flag=pnp_flag, previous_pose=None)
                raw_dist = pnp_result["distance_m"]
                if raw_dist is not None:
                    corrected_dist = (raw_dist - intercept) / slope if use_regression else raw_dist

            # --- 输出分支 ---
            if headless:
                # 处理 stdin 命令
                cmd = cmd_queue.get()
                while cmd is not None:
                    cmd_type = cmd[0]
                    if cmd_type == "quit":
                        _status_line("")
                        _info_line("Exiting.")
                        return
                    elif cmd_type == "save":
                        if ids is not None and raw_dist is not None:
                            if collect_mode:
                                d_str = f"d{int(round(current_distance * 100)):03d}"
                                path = os.path.join(args.save_dir, f"{d_str}_{saved:03d}.jpg")
                            else:
                                path = os.path.join(args.save_dir,
                                                    f"measure_{saved:03d}_raw{raw_dist:.3f}m.jpg")
                            cv2.imwrite(path, frame)
                            _status_line("")  # 清状态行
                            _info_line(f"[Saved {saved}] {path}  (raw={raw_dist:.3f}m, corr={corrected_dist:.3f}m)")
                            saved += 1
                        else:
                            _info_line("[Skip] No tag detected, frame not saved.")
                    elif cmd_type == "distance":
                        try:
                            val = float(cmd[1])
                            if val <= 0:
                                raise ValueError
                            old = current_distance
                            current_distance = val
                            collect_mode = True
                            _info_line(f"[Distance] {old:.3f} → {current_distance:.3f} m")
                        except (ValueError, TypeError):
                            _info_line(f"[WARN] Invalid distance: '{cmd[1]}'")
                    cmd = cmd_queue.get()

                # 状态行：定时刷新
                if now - last_status >= args.status_interval:
                    if ids is not None and raw_dist is not None:
                        dist_str = f"raw={raw_dist:.3f}m"
                        if use_regression:
                            dist_str += f"  corr={corrected_dist:.3f}m"
                        if collect_mode:
                            dist_str += f"  [GT={current_distance:.3f}m]"
                        _status_line(f"[Tag:{tag_id}] {dist_str}  |  FPS:{fps:.1f}  |  saved:{saved}")
                    else:
                        hint = "  [GT={:.3f}m]".format(current_distance) if collect_mode else ""
                        _status_line(f"[No tag]{hint}  |  FPS:{fps:.1f}  |  saved:{saved}")
                    last_status = now

            else:
                # --- GUI 模式（原有行为） ---
                if ids is not None:
                    cv2.aruco.drawDetectedMarkers(proc, corners, ids)

                display = draw_overlay(proc, raw_dist or 0, corrected_dist or 0,
                                       tag_id or 0, fps, ids is not None,
                                       use_regression, method_str)
                cv2.imshow("Live Distance Measurement", display)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("s") and ids is not None:
                    path = os.path.join(args.save_dir, f"measure_{saved:03d}_raw{raw_dist:.3f}m.jpg")
                    cv2.imwrite(path, frame)
                    print(f"Saved: {path}")
                    saved += 1

    except KeyboardInterrupt:
        if headless:
            _info_line("Interrupted.")
    finally:
        cap.release()
        if headless:
            _stdin_raw_off()
            # 确保终端回到干净状态
            sys.stdout.write("\n")
            sys.stdout.flush()
        else:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
