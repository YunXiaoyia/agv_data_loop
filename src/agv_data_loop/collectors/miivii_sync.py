"""米文 (MiiVii APEX AD10) 硬件触发时间戳解析与跨相机对齐模块。

用于把 V4L2 GMSL 相机（如 SG2-AR0233 @ 30 Hz）的取帧时刻精确反推并锁定到
`/dev/miivii-sync-out-a` 的硬件曝光触发上升沿，消除以下两类软件滞后：
  1. 传感器曝光+读出到 Tegra VI 帧尾 (EOF) 的固定延迟（SG2-AR0233 实测 ~35.15 ms）；
  2. OpenCV `cap.retrieve()` CPU 转码 (UYVY->BGR) 及 Python 调度抖动（~4–25 ms）。

设计要点（均已在老域控实机验证）：
  - 进程级只读单例线程：1~3 路 V4L2 相机共享同一个 `/dev/miivii-sync-out-a` 监听线程，
    不与系统 `GmslServer` 争抢配置口，不修改硬件触发频率。
  - 抗抢包与抗回放：`GmslServer` 共读内核 FIFO 时会偶发抢走脉冲或触发历史回放突发包；
    通过严格单调过滤 + 周期锚点网格重建，在 2 秒静默窗口内可无漂移重建被抢脉冲。
  - 室内无星冷启动容错：当域控刚在室内开机且外部 GPS 尚未锁相时，米文 MCU 时钟可能相对
    Linux `CLOCK_REALTIME` 偏移数毫秒（实测约 13 ms）。对阻塞等待触发中断返回的新鲜包，
    若 `|host_recv - raw_pulse| > 2 ms` 则自动按滑动中位数校准回 `CLOCK_REALTIME`，
    与三台走 `eth0` PTP 的激光雷达保持同轴；室外锁星后（偏差 < 2 ms）自动直用硬件原戳。
"""

from __future__ import annotations

from collections import deque
import math
import os
import statistics
import struct
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple


DEFAULT_SYNC_DEVICE = "/dev/miivii-sync-out-a"
DEFAULT_TEGRA_OFFSET_SYSFS = "/sys/devices/system/clocksource/clocksource0/offset_ns"

# 经实机标定的 SG2-AR0233 @ 30 Hz 参数：触发沿到 VI EOF 稳定在 ~35.15 ms，
# 因此最小延迟设 15 ms 可稳妥跳过下一帧触发沿（~1.8 ms），匹配单帧窗口 [15, 15 + 33.3] ms。
DEFAULT_MIN_DELAY_S = 0.015
DEFAULT_MAX_DELAY_S = 0.120
DEFAULT_MAX_ANCHOR_AGE_S = 2.0
DEFAULT_PERIOD_S = 1.0 / 30.0


def parse_miivii_sync_out_a_packet(buf: bytes) -> Optional[Tuple[int, int]]:
    """解析 `/dev/miivii-sync-out-a` 帧头与 UTC 纳秒时间戳。

    报文布局（>=15 字节）：
      [0]     = 0xFE
      [1]     = 0x02
      [2]     = camera_bitmask（如 0xFF）
      [3..5]  = 保留字节
      [6..13] = 小端 uint64 硬件触发 UTC 时间戳（纳秒）
      [14]    = buf[0..13] 逐字节异或校验
    """
    if len(buf) < 15 or buf[0] != 0xFE or buf[1] != 0x02:
        return None
    xor_val = 0
    for b in buf[:14]:
        xor_val ^= b
    if xor_val != buf[14]:
        return None
    ts_ns = struct.unpack_from("<Q", buf, 6)[0]
    if ts_ns <= 0:
        return None
    return int(ts_ns), int(buf[2])


def read_tegra_clocksource_offset_ns(
    sysfs_path: str = DEFAULT_TEGRA_OFFSET_SYSFS,
) -> Optional[int]:
    """读取 Jetson Orin L4T 35.x `tegra-capture-vi` 所用的时钟偏移 `offset_ns`。"""
    try:
        with open(sysfs_path, "r", encoding="utf-8") as fh:
            raw = fh.read().strip()
        if not raw:
            return None
        return int(raw)
    except OSError:
        return None
    except ValueError:
        return None


def clock_monotonic_raw_s() -> float:
    """获取 `CLOCK_MONOTONIC_RAW`（秒）；在不支持的平台回退 `time.monotonic()`。"""
    clk_id = getattr(time, "CLOCK_MONOTONIC_RAW", None)
    if clk_id is not None:
        try:
            return float(time.clock_gettime(clk_id))
        except Exception:
            pass
    return float(time.monotonic())


def resolve_v4l2_eof_realtime_s(
    pos_msec: float,
    grab_realtime_s: float,
    grab_mono_raw_s: float,
    grab_mono_s: float,
    tegra_offset_ns: Optional[int],
) -> float:
    """把 OpenCV `CAP_PROP_POS_MSEC`（底层 `v4l2_buffer.timestamp`）换算为 `CLOCK_REALTIME` 帧尾时刻。

    换算优先级：
      1. Jetson Tegra VI：`v4l2_ts = CLOCK_MONOTONIC_RAW + sysfs offset_ns`（可抗 Python/CPU 卡顿）；
      2. 标准 Linux V4L2：`v4l2_ts = CLOCK_MONOTONIC`；
      3. 直接为 `CLOCK_REALTIME` 秒级时间戳；
      4. 无法识别或 `pos_msec <= 0` 时，回退到 `cap.grab()` 返回瞬间的 `grab_realtime_s`。
    """
    if not math.isfinite(pos_msec) or pos_msec <= 0.0:
        return float(grab_realtime_s)

    pos_s = float(pos_msec) * 1e-3

    # 候选 1：Tegra VI (CLOCK_MONOTONIC_RAW + offset_ns)
    if tegra_offset_ns is not None:
        delta_tegra = pos_s - (float(grab_mono_raw_s) + float(tegra_offset_ns) * 1e-9)
        if -0.5 <= delta_tegra <= 0.05:
            return float(grab_realtime_s) + delta_tegra

    # 候选 2：标准 Linux V4L2 (CLOCK_MONOTONIC)
    delta_mono = pos_s - float(grab_mono_s)
    if -0.5 <= delta_mono <= 0.05:
        return float(grab_realtime_s) + delta_mono

    # 候选 3：本身已是 Unix CLOCK_REALTIME
    if abs(pos_s - float(grab_realtime_s)) <= 0.5:
        return pos_s

    return float(grab_realtime_s)


def should_retrieve_on_sync_grid(
    trig_ts: float,
    target_hz: float,
    last_slot_idx: Optional[int],
    last_retrieved_trig_ts: Optional[float],
    period_s: float = DEFAULT_PERIOD_S,
) -> Tuple[bool, Optional[int]]:
    """录制态 30 Hz -> 10 Hz（或更低帧率）硬件触发网格对齐降采样。

    效果：
      - 将 30 Hz 触发脉冲映射到最贴近整 `1/target_hz` 边界（如 `.000 / .100 / .200 s`）的脉冲，
        使相机曝光沿自然紧贴 10 Hz 前雷达 `/front_points`（实测差 ~0.2 ms）；
      - 多路 GMSL 相机收到同一 `trig_ts` 时计算出完全相同的 `slot_idx`，确保前/左/右三目
        始终解码同一微秒硬件曝光沿（相机间时间差 = 0.00 ms）。
    """
    if target_hz <= 0.0 or period_s <= 0.0:
        return True, last_slot_idx

    # 若目标帧率接近或高于硬件触发频率，则逐帧解码，不做跳帧
    if target_hz >= (0.85 / period_s):
        return True, last_slot_idx

    slot_idx = int(math.floor(trig_ts * target_hz + 0.5))
    if last_slot_idx is not None and slot_idx <= last_slot_idx:
        return False, last_slot_idx

    # 仅挑选最贴近整 `1/target_hz` 网格点（如 .000/.100/.200s）的那一拍硬件脉冲；
    # 若因偶发硬件丢帧导致超过 1.35 个周期未取帧，则放行当前帧防止断流。
    slot_center = float(slot_idx) / target_hz
    near_grid = abs(trig_ts - slot_center) <= (0.55 * period_s)
    overdue = (
        last_retrieved_trig_ts is not None
        and (trig_ts - last_retrieved_trig_ts) >= (1.35 / target_hz)
    )
    if not near_grid and not overdue:
        return False, last_slot_idx

    return True, slot_idx


class SyncPulseMatcher:
    """线程安全的米文硬触发脉冲状态机与帧尾-触发沿匹配器（纯逻辑，便于离线单测）。"""

    def __init__(
        self,
        min_delay_s: float = DEFAULT_MIN_DELAY_S,
        max_delay_s: float = DEFAULT_MAX_DELAY_S,
        max_anchor_age_s: float = DEFAULT_MAX_ANCHOR_AGE_S,
        default_period_s: float = DEFAULT_PERIOD_S,
        bias_deadband_s: float = 0.002,
        blocking_read_min_s: float = 0.005,
        max_history: int = 128,
    ) -> None:
        self.min_delay_s = float(min_delay_s)
        self.max_delay_s = float(max_delay_s)
        self.max_anchor_age_s = float(max_anchor_age_s)
        self.bias_deadband_s = float(bias_deadband_s)
        self.blocking_read_min_s = float(blocking_read_min_s)

        self._lock = threading.Lock()
        self._pulses: Deque[float] = deque(maxlen=max(16, int(max_history)))
        self._period_samples: Deque[float] = deque(maxlen=15)
        self._bias_samples: Deque[float] = deque(maxlen=9)
        self._period_s: float = float(default_period_s)
        self._effective_bias_s: float = 0.0
        self._bias_jump_streak: int = 0
        self._latest_raw_ns: int = 0
        self._latest_anchor_s: Optional[float] = None
        self._last_pulse_mono: float = 0.0
        self._pulse_count: int = 0
        self._replay_dropped: int = 0

    def add_pulse(
        self,
        raw_ts_ns: int,
        host_recv_s: float,
        read_elapsed_s: float = 0.033,
        now_mono: Optional[float] = None,
    ) -> bool:
        """写入一条来自 `/dev/miivii-sync-out-a` 的脉冲记录。

        返回 True 表示作为有效新脉冲采纳；False 表示属于 FIFO 历史回放包或异常包已丢弃。
        """
        if raw_ts_ns <= 0:
            return False
        raw_s = float(raw_ts_ns) * 1e-9
        host_s = float(host_recv_s)
        mono = float(time.monotonic() if now_mono is None else now_mono)

        with self._lock:
            # 1. 过滤内核 FIFO 回放的旧脉冲（如 GmslServer 共读时瞬时回吐的 200 ms 前历史帧）
            if self._latest_raw_ns > 0 and raw_ts_ns <= self._latest_raw_ns:
                backward_s = (self._latest_raw_ns - raw_ts_ns) * 1e-9
                # 仅当发生真实多秒校时回跳且新戳贴合当前系统时间时才重置状态
                if backward_s > 5.0 and abs(raw_s - host_s) < 0.05:
                    self._reset_locked()
                else:
                    self._replay_dropped += 1
                    return False

            # 2. 更新触发周期估计（仅采纳单步合理间隔，避免丢包多倍周期污染）
            if self._latest_raw_ns > 0:
                dt_raw = (raw_ts_ns - self._latest_raw_ns) * 1e-9
                if 0.010 <= dt_raw <= 0.120:
                    if (
                        not self._period_samples
                        or abs(dt_raw - self._period_s) <= 0.25 * self._period_s
                    ):
                        self._period_samples.append(dt_raw)
                        self._period_s = float(statistics.median(self._period_samples))

            # 3. 仅在真实阻塞等待触发中断的读包上估计 MCU <-> CLOCK_REALTIME 偏移
            if read_elapsed_s >= self.blocking_read_min_s:
                bias = host_s - raw_s
                if self._bias_samples:
                    prev_med = float(statistics.median(self._bias_samples))
                    if abs(bias - prev_med) > 0.020:
                        self._bias_jump_streak += 1
                        if self._bias_jump_streak >= 3:
                            # 连续 3 次检测到大幅时钟跳变（例如 chrony 首次锁星阶跃），平滑重建队列
                            self._pulses.clear()
                            self._bias_samples.clear()
                            self._bias_jump_streak = 0
                    else:
                        self._bias_jump_streak = 0
                self._bias_samples.append(bias)
                med_bias = float(statistics.median(self._bias_samples))
                # 偏差 <= 2 ms（室外锁星/守时正常态）直接保留硬件原始高精度时间戳；
                # 偏差 > 2 ms（室内冷启动未授时 MCU 漂移）自动平移回 Linux CLOCK_REALTIME 对齐 PTP 雷达。
                self._effective_bias_s = (
                    0.0 if abs(med_bias) <= self.bias_deadband_s else med_bias
                )

            eff_s = raw_s + self._effective_bias_s
            # 若刚启动且首包属于尚未校准的非阻塞积压包且与系统时间差 > 5s，暂不入队以免污染锚点
            if not self._bias_samples and abs(eff_s - host_s) > 5.0:
                self._latest_raw_ns = raw_ts_ns
                return False

            self._latest_raw_ns = raw_ts_ns
            self._latest_anchor_s = eff_s
            self._last_pulse_mono = mono
            self._pulse_count += 1
            if not self._pulses or eff_s > self._pulses[-1] + 1e-6:
                self._pulses.append(eff_s)
            return True

    def _reset_locked(self) -> None:
        self._pulses.clear()
        self._period_samples.clear()
        self._bias_samples.clear()
        self._effective_bias_s = 0.0
        self._bias_jump_streak = 0
        self._latest_raw_ns = 0
        self._latest_anchor_s = None

    def match(self, eof_realtime_s: float) -> Tuple[Optional[float], str]:
        """根据图像帧尾时刻 `eof_realtime_s` 匹配对应的硬件曝光触发沿。

        返回 `(matched_trig_ts, source)`：
          - `source == "miivii_sync_out_a"`：直接命中单帧历史窗口 `[min_delay, min_delay + period]`；
          - `source == "miivii_sync_out_a_grid"`：该脉冲被 `GmslServer` 抢走，按精确周期锚点网格重建；
          - `source == "fallback_eof"`：无有效脉冲或静默超过 `max_anchor_age_s`，返回 `(None, "fallback_eof")`。
        """
        eof = float(eof_realtime_s)
        with self._lock:
            anchor = self._latest_anchor_s
            if anchor is None or abs(eof - anchor) > self.max_anchor_age_s:
                return None, "fallback_eof"

            period = max(0.005, self._period_s)
            # 单帧窗口上限取 min(max_delay, min_delay + period)，严格排除更早一帧与下一帧触发沿
            win_hi = min(self.max_delay_s, self.min_delay_s + period)

            # 1. 直接查最近脉冲（倒序扫描，取窗口内最新一条）
            for p_ts in reversed(self._pulses):
                delay = eof - p_ts
                if self.min_delay_s <= delay <= win_hi:
                    return p_ts, "miivii_sync_out_a"
                if delay > win_hi:
                    break

            # 2. 若对应脉冲被 GmslServer 从共享 FIFO 抢走，按最新锚点与实测周期重建唯一网格点
            k = math.floor((eof - self.min_delay_s - anchor) / period)
            cand = anchor + float(k) * period
            delay = eof - cand
            if self.min_delay_s <= delay <= min(self.max_delay_s, self.min_delay_s + period + 1e-4):
                return cand, "miivii_sync_out_a_grid"

            return None, "fallback_eof"

    def period_s(self) -> float:
        with self._lock:
            return float(self._period_s)

    def status(self, now_mono: Optional[float] = None) -> Dict[str, Any]:
        mono = float(time.monotonic() if now_mono is None else now_mono)
        with self._lock:
            age_s = (
                round(max(0.0, mono - self._last_pulse_mono), 3)
                if self._pulse_count > 0
                else None
            )
            return {
                "pulse_count": int(self._pulse_count),
                "replay_dropped": int(self._replay_dropped),
                "period_ms": round(self._period_s * 1000.0, 3),
                "clock_bias_ms": round(self._effective_bias_s * 1000.0, 3),
                "last_pulse_age_s": age_s,
                "locked": bool(age_s is not None and age_s <= self.max_anchor_age_s),
            }


class MiiviiSyncOutMonitor:
    """进程级只读 `/dev/miivii-sync-out-a` 单例监听服务（多路 GMSL 相机共享）。"""

    def __init__(self, device_path: str = DEFAULT_SYNC_DEVICE) -> None:
        self.device_path = str(device_path)
        self.matcher = SyncPulseMatcher()
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self.available: bool = False
        self.last_error: str = ""

    def ensure_started(self) -> bool:
        """若当前主机存在可读的 `/dev/miivii-sync-out-a`，则懒启动唯一后台监听线程。"""
        if os.name == "nt":
            return False
        if not (os.path.exists(self.device_path) and os.access(self.device_path, os.R_OK)):
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_evt.clear()
            self._thread = threading.Thread(
                target=self._read_loop,
                name="miivii-sync-out-a",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self) -> None:
        self._stop_evt.set()
        with self._lock:
            th = self._thread
            self._thread = None
        if th is not None and th.is_alive():
            th.join(timeout=1.5)

    def _read_loop(self) -> None:
        while not self._stop_evt.is_set():
            fd: Optional[int] = None
            try:
                fd = os.open(self.device_path, os.O_RDONLY)
                self.available = True
                self.last_error = ""
                while not self._stop_evt.is_set():
                    t0 = time.monotonic()
                    buf = os.read(fd, 64)
                    t1 = time.monotonic()
                    if not buf:
                        time.sleep(0.01)
                        continue
                    parsed = parse_miivii_sync_out_a_packet(buf)
                    if parsed is None:
                        continue
                    ts_ns, _mask = parsed
                    self.matcher.add_pulse(
                        raw_ts_ns=ts_ns,
                        host_recv_s=time.time(),
                        read_elapsed_s=(t1 - t0),
                        now_mono=t1,
                    )
            except Exception as exc:
                self.available = False
                self.last_error = f"{type(exc).__name__}: {exc}"
                self._stop_evt.wait(1.0)
            finally:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

    def match(self, eof_realtime_s: float) -> Tuple[Optional[float], str]:
        return self.matcher.match(eof_realtime_s)

    def period_s(self) -> float:
        return self.matcher.period_s()

    def status(self) -> Dict[str, Any]:
        st = self.matcher.status()
        st["device"] = self.device_path
        st["available"] = self.available
        if self.last_error:
            st["last_error"] = self.last_error
        return st


_SINGLETON_LOCK = threading.Lock()
_SINGLETON_MONITORS: Dict[str, MiiviiSyncOutMonitor] = {}


def get_miivii_sync_monitor(
    device_path: str = DEFAULT_SYNC_DEVICE,
    auto_start: bool = True,
) -> Optional[MiiviiSyncOutMonitor]:
    """获取进程级共享的 `/dev/miivii-sync-out-a` 监听单例；无此设备时返回 `None`。"""
    if os.name == "nt":
        return None
    if not (os.path.exists(device_path) and os.access(device_path, os.R_OK)):
        return None
    with _SINGLETON_LOCK:
        mon = _SINGLETON_MONITORS.get(device_path)
        if mon is None:
            mon = MiiviiSyncOutMonitor(device_path=device_path)
            _SINGLETON_MONITORS[device_path] = mon
    if auto_start:
        mon.ensure_started()
    return mon
