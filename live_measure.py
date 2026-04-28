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
import sys
import threading
import time

import cv2
import numpy as np

from camera_profile import CameraProfile
from config import get_config
from vision.camera import CameraSession, FpsCounter, open_camera
from vision.detector import create_detector, detect_tag
from vision.pnp import solve_pose_stable, PoseSmoother

TAG_COLORS = [(0, 255, 0), (255, 255, 0), (0, 255, 255),
              (255, 0, 255), (255, 128, 0), (128, 255, 0)]

# Unix-only imports for headless mode
try:
    import select
    import termios
    _HAS_TERMIOS = True
except ImportError:
    _HAS_TERMIOS = False
    select = None  # type: ignore
    termios = None  # type: ignore


# ---------------------------------------------------------------------------
# Headless 模式的 stdin 非阻塞读取（raw 模式 + 后台线程）
# Unix only — Windows lacks termios
# ---------------------------------------------------------------------------
if _HAS_TERMIOS:
    _stdin_fd = sys.stdin.fileno()
else:
    _stdin_fd = None
_stdin_old_attrs = None
_stdin_buf = ""


def _require_headless():
    """Raise a clear error if headless mode is unavailable on this platform."""
    if not _HAS_TERMIOS:
        raise SystemExit(
            "Headless mode requires Unix (Linux/macOS) — 'termios' module not available.\n"
            "On Windows, use GUI mode instead (omit --headless)."
        )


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

    # --- Camera session ---
    if os.path.exists(args.profile):
        session = CameraSession.from_profile(args.profile)
        cfg.set_override("camera_profile", args.profile)
    else:
        _info_line(f"[WARN] Profile not found: {args.profile}")
        _info_line(f"[WARN] Falling back to embedded camera params from pipeline_config.json")
        cfg.set_override("camera_profile", None)
        session = CameraSession.from_embedded_config(cfg)

    # --- 平台检测 ---
    import platform
    machine = platform.uname().machine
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
    smoother = PoseSmoother(alpha=0.6)  # EMA smoothing (aligns with live_pose.py)
    _held_count = 0

    saved = 0
    last_status = 0.0
    fps = 0.0
    fps_counter = FpsCounter()
    selected_tag_id = None  # None = auto-select closest
    show_all = False
    method_str = "raw+dist" if args.raw_detect else "undistorted"

    # --- headless 模式初始化 ---
    headless = args.headless or (args.collect is not None)
    current_distance = args.collect  # None = not in collect mode; float = current tag distance
    collect_mode = current_distance is not None

    if headless:
        _require_headless()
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
                elif c.lower() == "a":
                    cmd_queue.put(("tag_show_all",))
                elif c.lower() == "d":
                    if _stdin_buf:
                        cmd_queue.put(("distance", _stdin_buf))
                        _stdin_buf = ""
                    cmd_queue.put(("tag_auto",))
                elif c.lower() == "t":
                    if _stdin_buf:
                        try:
                            cmd_queue.put(("tag_select", _stdin_buf))
                        except ValueError:
                            pass
                        _stdin_buf = ""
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

            fps = fps_counter.update()

            proc, K, dist_coeffs = session.prepare(frame, raw_detect=args.raw_detect)

            corners, ids = detect_tag(proc, detector=detector, config=cfg)
            n_tags = len(ids) if ids is not None else 0

            raw_dist = corrected_dist = None
            tag_id = None
            tag_dists = []

            if n_tags > 0:
                ids_flat = [int(ids[i][0]) for i in range(n_tags)]
                # Quick distance estimates
                for i in range(n_tags):
                    quick = solve_pose_stable([corners[i]], K, tag_size, dist_coeffs,
                                              flag="HOMOGRAPHY")
                    tag_dists.append(quick.get("distance_m", float("inf")))

                # Resolve target tag
                if selected_tag_id is not None and selected_tag_id in ids_flat:
                    target_idx = ids_flat.index(selected_tag_id)
                else:
                    target_idx = int(np.argmin(tag_dists))
                    selected_tag_id = ids_flat[target_idx]

                tag_id = selected_tag_id
                pnp_flag = cfg.algorithms.get_flag("pnp", "IPPE_SQUARE")
                pnp_result = solve_pose_stable([corners[target_idx]], K, tag_size,
                                               dist_coeffs=dist_coeffs,
                                               flag=pnp_flag,
                                               previous_pose=smoother.previous_pose,
                                               held_count=_held_count)
                _held_count = pnp_result.get("held_count", 0)
                raw_dist = pnp_result["distance_m"]
                if raw_dist is not None:
                    corrected_dist = (raw_dist - intercept) / slope if use_regression else raw_dist
                    quat = pnp_result.get("quat")
                    tvec = pnp_result.get("tvec")
                    if quat is not None and tvec is not None:
                        smoother.update(quat, tvec)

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
                    elif cmd_type == "tag_select":
                        try:
                            tid = int(cmd[1])
                            if n_tags > 0 and tid in ids_flat:
                                selected_tag_id = tid
                                show_all = False
                                _info_line(f"[Tag] Locked to ID:{tid}")
                            else:
                                _info_line(f"[WARN] Tag ID:{tid} not in frame")
                        except ValueError:
                            pass
                    elif cmd_type == "tag_show_all":
                        show_all = not show_all
                        if show_all:
                            selected_tag_id = None
                        _info_line(f"[Tag] {'ALL' if show_all else 'auto'}")
                    elif cmd_type == "tag_auto":
                        selected_tag_id = None
                        show_all = False
                        _info_line("[Tag] Auto-select closest")
                    cmd = cmd_queue.get()

                # 状态行：定时刷新
                now = time.time()
                if now - last_status >= args.status_interval:
                    if n_tags > 0 and raw_dist is not None:
                        if show_all:
                            # List all tags
                            sys.stdout.write(f"\r\033[K{'='*60}\n")
                            for i in range(n_tags):
                                tid = ids_flat[i]
                                d = tag_dists[i]
                                sys.stdout.write(f"\r\033[K  ID:{tid}  dist={d:.3f}m\n")
                            sys.stdout.write(f"\r\033[K{'='*60}\n")
                            sys.stdout.write(f"\r\033[K  FPS:{fps:.1f}  |  saved:{saved}")
                        else:
                            dist_str = f"raw={raw_dist:.3f}m"
                            if use_regression:
                                dist_str += f"  corr={corrected_dist:.3f}m"
                            if collect_mode:
                                dist_str += f"  [GT={current_distance:.3f}m]"
                            mode_str = f" [{n_tags}t]" if n_tags > 1 else ""
                            _status_line(f"[Tag:{tag_id}{mode_str}] {dist_str}  |  FPS:{fps:.1f}  |  saved:{saved}")
                    else:
                        hint = "  [GT={:.3f}m]".format(current_distance) if collect_mode else ""
                        _status_line(f"[No tag]{hint}  |  FPS:{fps:.1f}  |  saved:{saved}")
                    last_status = now

            else:
                # --- GUI 模式 ---
                # Draw all tag outlines
                if n_tags > 0:
                    for i in range(n_tags):
                        c = corners[i].reshape(4, 2).astype(np.int32)
                        tid = int(ids[i][0])
                        color = TAG_COLORS[tid % len(TAG_COLORS)]
                        cv2.polylines(proc, [c], True, color, 2)
                        cv2.putText(proc, f"ID:{tid}", (c[0][0], c[0][1] - 6),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                mode_extra = f" [{n_tags}t]" if n_tags > 1 else ""
                display = draw_overlay(proc, raw_dist or 0, corrected_dist or 0,
                                       tag_id or 0, fps, n_tags > 0,
                                       use_regression, method_str + mode_extra)
                cv2.imshow("Live Distance Measurement", display)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("s") and n_tags > 0:
                    path = os.path.join(args.save_dir, f"measure_{saved:03d}_raw{raw_dist:.3f}m.jpg")
                    cv2.imwrite(path, frame)
                    print(f"Saved: {path}")
                    saved += 1
                elif ord("0") <= key <= ord("9"):
                    tid = key - ord("0")
                    if n_tags > 0 and tid in ids_flat:
                        selected_tag_id = tid
                        show_all = False
                elif key in (ord("a"), ord("A")):
                    show_all = not show_all
                    if show_all:
                        selected_tag_id = None
                elif key in (8, ord("d"), ord("D")):  # Backspace or 'd'
                    selected_tag_id = None
                    show_all = False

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
