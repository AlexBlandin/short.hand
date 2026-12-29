#!/usr/bin/env -S uv run -qqs
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "tqdm",
#   "rich",
# ]
# ///
#
"""
What if progress bars actually told you about what happened?

Copyright 2025 Alex Blandin
"""

from __future__ import annotations

import argparse
import heapq
import math
import random
import shutil
import time
from collections import deque
from collections.abc import Iterable, Iterator, Sized
from enum import Enum, auto
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
  from rich.console import Console

# ruff: noqa: PLR0913

T = TypeVar("T")

__all__ = [
  # Core engine
  "PercentileStats",
  "SamplingMode",
  # Wrappers
  "PercentileTQDM",
  "PercentileTQDMRich",
  "PercentileRich",
  "PercentileTracker",
  # Rich components
  "PercentileRichColumn",
  "RichTrack",
  # Strategy constants
  "SERIES_POOLING",
  "SERIES_LTTB",
  "SERIES_VW",
  "DIST_STRIDE",
  "DIST_POOLING",
  "DIST_VW",
]

# --- Strategy Constants ---
SERIES_POOLING = "pooling"
SERIES_LTTB = "lttb"
SERIES_VW = "vw"

DIST_STRIDE = "stride"
DIST_POOLING = "pooling"
DIST_VW = "vw"


class SamplingMode(Enum):
  """Controls when speed samples are captured.

  EAGER: Sample every update() call. Best for slow iterations (<10/s).
  THROTTLED: Sample at min_interval spacing. Default, balances accuracy and overhead.
  FRONTEND: Defer sampling until get_status_dict() is called. Matches frontend refresh rate.
  """

  EAGER = auto()
  THROTTLED = auto()
  FRONTEND = auto()


class PercentileStats:
  """
  Core engine for tracking progress statistics, handling history, decimation, and generating analysis reports.

  Independent of the display frontend.
  """

  __slots__ = (
    "total",
    "n",
    "window_size",
    "history_limit",
    "tail_size",
    "q_lo",
    "q_hi",
    "log_scale",
    "linear_width",
    "series_strategy",
    "dist_strategy",
    "smart_threshold",
    "min_interval",
    "show_histograms",
    "compact_report",
    "sampling_mode",
    "recent_speeds",
    "history_series",
    "history_timestamps",
    "history_dist",
    "tail_min_heap",
    "tail_max_heap",
    "global_min",
    "global_max",
    "total_samples",
    "stride_offset",
    "decimation_log",
    "last_update_time",
    "start_time",
    "last_history_update",
    "showed_report",
    "_pending_n",
    "_pending_start_time",
  )

  def __init__(
    self,
    total: int | None = None,
    window_size: int = 1000,
    history_limit: int = 4000,
    tail_size: int = 100,
    quantile_range: tuple[float, float] = (0.10, 0.90),
    log_scale: bool = True,  # noqa: FBT001, FBT002
    show_histograms: bool = True,  # noqa: FBT001, FBT002
    compact_report: bool = False,  # noqa: FBT001, FBT002
    linear_width: float | None = None,
    series_strategy: str = SERIES_POOLING,
    dist_strategy: str = DIST_STRIDE,
    smart_threshold: float = 2.0,
    min_interval: float = 0.1,
    sampling_mode: SamplingMode = SamplingMode.THROTTLED,
  ):
    self.total = total
    self.n = 0
    self.window_size = window_size
    self.history_limit = history_limit
    self.tail_size = tail_size
    self.q_lo, self.q_hi = quantile_range
    self.log_scale = log_scale
    self.linear_width = linear_width
    self.series_strategy = series_strategy
    self.dist_strategy = dist_strategy
    self.smart_threshold = smart_threshold
    self.min_interval = min_interval
    self.show_histograms = show_histograms
    self.compact_report = compact_report
    self.sampling_mode = sampling_mode

    # --- State ---
    self.recent_speeds = deque(maxlen=window_size)
    self.history_series = []  # (min, max, avg, weight)
    self.history_timestamps = []
    self.history_dist = []  # (value, weight)

    self.tail_min_heap = []  # Max-Heap of K smallest (stores -val)
    self.tail_max_heap = []  # Min-Heap of K largest

    self.global_min = float("inf")
    self.global_max = float("-inf")

    self.total_samples = 0
    self.stride_offset = 0
    self.decimation_log = []

    self.last_update_time = time.time()
    self.start_time = time.time()
    self.last_history_update = 0.0

    self.showed_report = False

    # --- Pending updates for FRONTEND mode ---
    self._pending_n = 0
    self._pending_start_time: float | None = None

  def update(self, n: int = 1):
    """Ingest new progress data."""
    now = time.time()
    self.n += n

    if self.sampling_mode == SamplingMode.FRONTEND:
      # Defer sampling until get_status_dict() is called
      if self._pending_start_time is None:
        self._pending_start_time = self.last_update_time
      self._pending_n += n
      self.last_update_time = now
      return

    dt = now - self.last_update_time
    self.last_update_time = now

    if dt > 0:
      current_speed = n / dt
      self._record_sample(current_speed, now)

  def _flush_pending(self):
    """Flush pending updates in FRONTEND mode. Called by get_status_dict()."""
    if self._pending_n == 0 or self._pending_start_time is None:
      return

    now = time.time()
    dt = now - self._pending_start_time
    if dt > 0:
      # Calculate aggregate speed for the pending period
      current_speed = self._pending_n / dt
      self._record_sample(current_speed, now)

    # Reset pending state
    self._pending_n = 0
    self._pending_start_time = None

  def _record_sample(self, current_speed: float, now: float):
    """Record a speed sample to history."""
    self.recent_speeds.append(current_speed)

    # Global Extrema
    self.global_min = min(self.global_min, current_speed)
    self.global_max = max(self.global_max, current_speed)

    self.total_samples += 1

    # History capture based on sampling mode
    should_capture = (
      self.sampling_mode == SamplingMode.EAGER
      or not self.history_series
      or (now - self.last_history_update >= self.min_interval)
    )

    if should_capture:
      self.last_history_update = now

      # 1. Time Series
      self.history_series.append((current_speed, current_speed, current_speed, 1))
      self.history_timestamps.append(now)

      # 2. Distribution (Tail Filter)
      self._update_distribution(current_speed)

      # 3. Decimation
      if len(self.history_series) > self.history_limit:
        self._decimate_series()
      if len(self.history_dist) > self.history_limit:
        self._decimate_dist()

  def _update_distribution(self, current_speed):
    """Flow: Input -> TailMin -> TailMax -> Body."""
    val_to_max = None
    neg_val = -current_speed

    # Step A: Tail Min
    if len(self.tail_min_heap) < self.tail_size:
      heapq.heappush(self.tail_min_heap, neg_val)
    else:
      evicted_neg = heapq.heappushpop(self.tail_min_heap, neg_val)
      val_to_max = -evicted_neg

    # Step B: Tail Max
    val_to_body = None
    if val_to_max is not None:
      if len(self.tail_max_heap) < self.tail_size:
        heapq.heappush(self.tail_max_heap, val_to_max)
      else:
        val_to_body = heapq.heappushpop(self.tail_max_heap, val_to_max)

    # Step C: Body
    if val_to_body is not None:
      self.history_dist.append((val_to_body, 1))

  # --- Metrics Calculation ---

  def get_status_dict(self) -> dict[str, str]:
    """Returns dictionary with formatted strings for 'rate_lo', 'rate_hi', 'eta_lo', 'eta_hi'."""
    # Flush pending updates in FRONTEND mode
    if self.sampling_mode == SamplingMode.FRONTEND:
      self._flush_pending()

    d = {"rate_lo": "?", "rate_hi": "?", "eta_lo": "?", "eta_hi": "?"}

    is_finished = self.total is not None and self.n >= self.total

    # Calculate Percentiles
    v_lo, v_hi = 0, 0
    if is_finished:
      combined = []
      combined.extend([(-x, 1) for x in self.tail_min_heap])
      combined.extend(self.history_dist)
      combined.extend([(x, 1) for x in self.tail_max_heap])
      combined.sort()
      if combined:
        v_lo = self._get_weighted_percentile(self.q_lo, combined)
        v_hi = self._get_weighted_percentile(self.q_hi, combined)
    elif self.recent_speeds:
      sorted_recent = sorted(self.recent_speeds)
      n_len = len(sorted_recent)
      v_lo = sorted_recent[int(n_len * self.q_lo)]
      v_hi = sorted_recent[int(n_len * self.q_hi)]

    if v_hi == 0:
      return d

    # ETA
    if is_finished:
      d["eta_lo"] = "00:00"
      d["eta_hi"] = "00:00"
    elif self.total:
      remaining = self.total - self.n
      if remaining > 0:
        d["eta_lo"] = self.format_interval(remaining / v_hi)
        d["eta_hi"] = self.format_interval(remaining / v_lo)

    # Rate Display Mode
    # Determine main rate (smoothed) for context.
    # Since we are decoupled, we estimate smoothed rate from recent window or last.
    current_avg = sum(self.recent_speeds) / len(self.recent_speeds) if self.recent_speeds else 0

    # Heuristic: If 90th percentile is slow (<1 it/s), force s/it mode
    use_sit_mode = (v_hi > 0 and v_hi < 1.0) or (0 < current_avg < 1.0)

    if use_sit_mode:
      d["rate_lo"] = f"{1.0 / v_hi if v_hi > 0 else 0:.2f}"
      d["rate_hi"] = f"{1.0 / v_lo if v_lo > 0 else 0:.2f}"
      d["unit_mode"] = "s/it"
    else:
      d["rate_lo"] = f"{v_lo:.2f}"
      d["rate_hi"] = f"{v_hi:.2f}"
      d["unit_mode"] = "it/s"

    return d

  @staticmethod
  def format_interval(t):
    """Simple H:M:S formatter."""
    mins, s = divmod(int(t), 60)
    h, mins = divmod(mins, 60)
    if h:
      return f"{h:d}:{mins:02d}:{s:02d}"
    return f"{mins:02d}:{s:02d}"

  def _get_weighted_percentile(self, target_q, sorted_samples):
    if not sorted_samples:
      return 0.0
    total_weight = sum(s[1] for s in sorted_samples)
    if total_weight == 0:
      return 0.0
    target_sum = total_weight * target_q
    running_sum = 0.0
    for v, w in sorted_samples:
      running_sum += w
      if running_sum >= target_sum:
        return v
    return sorted_samples[-1][0]

  # --- Decimation Logic (Strategies) ---

  def _is_slow_mode(self):
    if self.smart_threshold <= 0:
      return False
    threshold_speed = 1.0 / self.smart_threshold
    return self.global_min < threshold_speed

  def _decimate_series(self):
    t0 = time.perf_counter()
    len_before = len(self.history_series)
    method = self.series_strategy

    if method in (SERIES_VW, SERIES_LTTB) and not self._is_slow_mode():
      method = SERIES_POOLING

    success = False
    if method == SERIES_LTTB:
      success = self._decimate_series_lttb()
    elif method == SERIES_VW:
      success = self._decimate_series_vw()

    if not success:
      method = SERIES_POOLING
      self._decimate_series_pooling()

    t1 = time.perf_counter()
    self.decimation_log.append((t1, f"Series({method})", t1 - t0, len_before, len(self.history_series), ""))

  def _decimate_series_pooling(self):
    new_data = []
    new_stamps = []
    for i in range(0, len(self.history_series) - 1, 2):
      d1, d2 = self.history_series[i], self.history_series[i + 1]
      w1, w2 = d1[3], d2[3]
      total_w = w1 + w2
      merged_avg = (d1[2] * w1 + d2[2] * w2) / total_w if total_w > 0 else 0
      new_data.append((min(d1[0], d2[0]), max(d1[1], d2[1]), merged_avg, total_w))
      t1, t2 = self.history_timestamps[i], self.history_timestamps[i + 1]
      new_stamps.append((t1 * w1 + t2 * w2) / total_w if total_w > 0 else t1)
    if len(self.history_series) % 2:
      new_data.append(self.history_series[-1])
      new_stamps.append(self.history_timestamps[-1])
    self.history_series = new_data
    self.history_timestamps = new_stamps

  def _decimate_series_lttb(self):
    data, times = self.history_series, self.history_timestamps
    source_len = len(data)
    if source_len < 4:
      return False
    target_len = source_len // 2
    every = (source_len - 2) / (target_len - 2)
    new_data, new_stamps = [data[0]], [times[0]]
    a = 0
    for i in range(target_len - 2):
      avg_range_start = int((i + 1) * every) + 1
      avg_range_end = min(int((i + 2) * every) + 1, source_len)
      avg_x, avg_y, avg_count = 0.0, 0.0, 0
      for j in range(avg_range_start, avg_range_end):
        avg_x += times[j]
        avg_y += data[j][2]
        avg_count += 1
      if avg_count > 0:
        avg_x /= avg_count
        avg_y /= avg_count

      range_start = int(i * every) + 1
      range_end = min(int((i + 1) * every) + 1, source_len)
      point_ax, point_ay = times[a], data[a][2]
      max_area, next_a = -1.0, range_start
      for j in range(range_start, range_end):
        area = abs((point_ax - avg_x) * (data[j][2] - point_ay) - (point_ax - times[j]) * (avg_y - point_ay)) * 0.5
        if area > max_area:
          max_area, next_a = area, j
      a = next_a
      new_data.append(data[a])
      new_stamps.append(times[a])
    new_data.append(data[-1])
    new_stamps.append(times[-1])
    self.history_series = new_data
    self.history_timestamps = new_stamps
    return True

  def _decimate_series_vw(self):
    data = [d[2] for d in self.history_series]
    times = self.history_timestamps
    n = len(data)
    target = n // 2
    if n < 4:
      return False
    heap = []
    left, right = list(range(-1, n - 1)), list(range(1, n + 1))
    valid = [True] * n

    def calc_area(i):
      l, r = left[i], right[i]
      if l == -1 or r == n:
        return float("inf")
      return 0.5 * abs(times[l] * (data[i] - data[r]) + times[i] * (data[r] - data[l]) + times[r] * (data[l] - data[i]))

    for i in range(n):
      heapq.heappush(heap, (calc_area(i), i))
    removed = 0
    while removed < (n - target) and heap:
      area, idx = heapq.heappop(heap)
      if not valid[idx]:
        continue
      valid[idx] = False
      removed += 1
      l, r = left[idx], right[idx]
      if l != -1:
        right[l] = r
        heapq.heappush(heap, (calc_area(l), l))
      if r != n:
        left[r] = l
        heapq.heappush(heap, (calc_area(r), r))
    if removed == 0:
      return False
    self.history_series = [self.history_series[i] for i in range(n) if valid[i]]
    self.history_timestamps = [self.history_timestamps[i] for i in range(n) if valid[i]]
    return True

  def _decimate_dist(self):
    t0 = time.perf_counter()
    len_before = len(self.history_dist)
    method = self.dist_strategy
    self.history_dist.sort()

    if len(self.history_dist) < 4:
      return

    if method == DIST_POOLING:
      self._decimate_dist_pooling()
    elif method == DIST_VW:
      if not self._decimate_dist_vw():
        method = f"{DIST_VW}->{DIST_STRIDE}"
        self._decimate_dist_stride()
    else:
      self._decimate_dist_stride()

    t1 = time.perf_counter()
    self.decimation_log.append((t1, f"Dist({method})", t1 - t0, len_before, len(self.history_dist), ""))

  def _decimate_dist_stride(self):
    start, end, middle = self.history_dist[0], self.history_dist[-1], self.history_dist[1:-1]
    new_middle = []
    for i in range(0, len(middle) - 1, 2):
      d1, d2 = middle[i], middle[i + 1]
      v_keep = d1[0] if self.stride_offset == 0 else d2[0]
      new_middle.append((v_keep, d1[1] + d2[1]))
    if len(middle) % 2:
      new_middle.append(middle[-1])
    self.stride_offset = 1 - self.stride_offset
    self.history_dist = [start] + new_middle + [end]

  def _decimate_dist_pooling(self):
    new_dist = []
    for i in range(0, len(self.history_dist) - 1, 2):
      d1, d2 = self.history_dist[i], self.history_dist[i + 1]
      w_total = d1[1] + d2[1]
      v_avg = (d1[0] * d1[1] + d2[0] * d2[1]) / w_total if w_total > 0 else 0
      new_dist.append((v_avg, w_total))
    if len(self.history_dist) % 2:
      new_dist.append(self.history_dist[-1])
    self.history_dist = new_dist

  def _decimate_dist_vw(self):
    points = []
    cum_w = 0.0
    for v, w in self.history_dist:
      points.append((cum_w, v))
      cum_w += w
    n, target = len(points), len(points) // 2
    if n < 4:
      return False
    heap, left, right, valid = [], list(range(-1, n - 1)), list(range(1, n + 1)), [True] * n

    def calc_area(i):
      l, r = left[i], right[i]
      if l == -1 or r == n:
        return float("inf")
      return 0.5 * abs(
        points[l][0] * (points[i][1] - points[r][1])
        + points[i][0] * (points[r][1] - points[l][1])
        + points[r][0] * (points[l][1] - points[i][1])
      )

    for i in range(n):
      heapq.heappush(heap, (calc_area(i), i))
    removed = 0
    while removed < (n - target) and heap:
      area, idx = heapq.heappop(heap)
      if not valid[idx]:
        continue
      valid[idx] = False
      removed += 1
      l, r = left[idx], right[idx]
      if l != -1:
        right[l] = r
        heapq.heappush(heap, (calc_area(l), l))
      if r != n:
        left[r] = l
        heapq.heappush(heap, (calc_area(r), r))
    if removed == 0:
      return False

    new_dist = []
    pending_weight = 0.0
    for i in range(n):
      val, w = self.history_dist[i]
      if valid[i]:
        new_dist.append((val, w + pending_weight))
        pending_weight = 0.0
      else:
        pending_weight += w
    if pending_weight > 0 and new_dist:
      last = new_dist[-1]
      new_dist[-1] = (last[0], last[1] + pending_weight)
    self.history_dist = new_dist
    return True

  # --- Report Generation ---

  def generate_report(self) -> str:
    """Generates the full ASCII analysis report as a string."""
    final_dist = list(self.history_dist)
    if self.total_samples > 0:
      final_dist.extend([(-x, 1) for x in self.tail_min_heap])
      final_dist.extend([(x, 1) for x in self.tail_max_heap])
    final_dist.sort()

    try:
      term_cols, _ = shutil.get_terminal_size(fallback=(80, 24))
    except Exception:
      term_cols = 80
    chart_width = max(40, term_cols - 30)
    bar_width = min(60, term_cols - 25)

    lines: list[str] = []
    count = self.total_samples
    info = f"\n{count} samples"
    if len(self.history_series) > 0:
      info += f" (Compression: {count / len(self.history_series):.1f}x)"
    if self.log_scale:
      info += " [Log/Asinh]"
    lines.append(info)

    if self.decimation_log:
      stats = {}
      for x in self.decimation_log:
        stats.setdefault(x[1], []).append(x)
      details = []
      for k, v in stats.items():
        t_ms = sum(x[2] for x in v) * 1000
        details.append(f"{k}: {len(v)}x {t_ms:.1f}ms")
      if details:
        lines.append(f"[Internal: {', '.join(details)}]")

    if self.compact_report:
      sl_line, _, _ = self._draw_sparkline(self.history_series, width=chart_width)
      lines.append(f"Speed: {self.global_min:.2f} [{sl_line}] {self.global_max:.2f} it/s")
    else:
      lines.append("Speed over Time (Left=Start):")
      # Chart Logic
      min_s, max_s = self.global_min, self.global_max
      if min_s < 1.0 and max_s > 1.0:
        lines.extend(self._draw_dual_axis_lines(self.history_series, chart_width))
      elif max_s < 1.0 and max_s > 0:
        # Slow mode: Invert
        samples = [1.0 / d[2] for d in self.history_series if d[2] > 0]
        lines.extend(self._draw_single_axis_lines(samples, chart_width, unit="s/it"))
      else:
        samples = [d[2] for d in self.history_series]
        lines.extend(self._draw_single_axis_lines(samples, chart_width, unit="it/s"))

    if not self.compact_report and final_dist:
      lines.append("\nSpeed Distribution:")
      lines.extend(self._draw_histogram_lines(final_dist, bar_width))

    self.showed_report = True
    return "\n".join(lines)

  def generate_rich_report(self):
    """Generates a Rich-formatted analysis report.

    Returns:
        A Rich renderable (Group of Panel and Table) or None if Rich is unavailable.
    """
    try:
      from rich.console import Group
      from rich.panel import Panel
      from rich.table import Table
      from rich.text import Text
    except ImportError:
      return None

    final_dist = list(self.history_dist)
    if self.total_samples > 0:
      final_dist.extend([(-x, 1) for x in self.tail_min_heap])
      final_dist.extend([(x, 1) for x in self.tail_max_heap])
    final_dist.sort()

    try:
      term_cols, _ = shutil.get_terminal_size(fallback=(80, 24))
    except Exception:
      term_cols = 80
    chart_width = max(40, term_cols - 30)

    # --- Summary Header ---
    count = self.total_samples
    summary_parts = [f"[bold]{count}[/bold] samples"]
    if len(self.history_series) > 0:
      summary_parts.append(f"Compression: [cyan]{count / len(self.history_series):.1f}x[/cyan]")
    if self.log_scale:
      summary_parts.append("[dim]Log/Asinh[/dim]")
    summary = " • ".join(summary_parts)

    # --- Speed Chart ---
    chart_lines = []
    if self.compact_report:
      sl_line, _, _ = self._draw_sparkline(self.history_series, width=chart_width)
      chart_lines.append(f"Speed: {self.global_min:.2f} [{sl_line}] {self.global_max:.2f} it/s")
    else:
      min_s, max_s = self.global_min, self.global_max
      if min_s < 1.0 and max_s > 1.0:
        chart_lines.extend(self._draw_dual_axis_lines(self.history_series, chart_width))
      elif max_s < 1.0 and max_s > 0:
        samples = [1.0 / d[2] for d in self.history_series if d[2] > 0]
        chart_lines.extend(self._draw_single_axis_lines(samples, chart_width, unit="s/it"))
      else:
        samples = [d[2] for d in self.history_series]
        chart_lines.extend(self._draw_single_axis_lines(samples, chart_width, unit="it/s"))

    chart_text = "\n".join(chart_lines)
    chart_panel = Panel(
      chart_text,
      title="[bold]Speed over Time[/bold]",
      subtitle=summary,
      border_style="blue",
    )

    renderables = [chart_panel]

    # --- Distribution Table ---
    if not self.compact_report and final_dist:
      table = Table(title="Speed Distribution", border_style="dim")
      table.add_column("Speed", style="cyan", justify="right")
      table.add_column("Bar", style="green")
      table.add_column("Count", style="yellow", justify="right")

      # Calculate histogram buckets
      buckets = 20
      lin_w = self.linear_width or 1.0
      sym_data = [(self._speed_to_sym_log(d[0]), d[1]) for d in final_dist] if self.log_scale else final_dist
      scaled = [(math.asinh(d[0] / lin_w), d[1]) for d in sym_data] if self.log_scale else sym_data

      vals = [x[0] for x in scaled]
      min_v, max_v = min(vals), max(vals)
      if min_v == max_v:
        max_v += 1e-6
      interval = (max_v - min_v) / buckets

      counts = [0.0] * buckets
      for v, w in scaled:
        idx = min(int((v - min_v) / interval), buckets - 1)
        counts[idx] += w

      max_c = max(counts) if counts else 0
      bar_width = 30

      for i, c in enumerate(counts):
        if c == 0:
          continue
        v_sc = min_v + (i * interval)
        v_real = self._sym_log_to_speed(math.sinh(v_sc) * lin_w) if self.log_scale else v_sc

        if v_real < 0.999:
          label = f"{1 / v_real:.2f} s/it"
        else:
          label = f"{v_real:.2f} it/s"

        bar_len = int((c / max_c) * bar_width) if max_c > 0 else 0
        bar = "█" * bar_len

        table.add_row(label, bar, str(int(c)))

      renderables.append(table)

    self.showed_report = True
    return Group(*renderables)

  def print_report(self, console=None, use_rich: bool | None = None):
    """Print the analysis report, using Rich formatting if available.

    Args:
        console: Optional Rich Console instance. If None and use_rich=True, creates one.
        use_rich: Whether to use Rich formatting. None auto-detects based on console.
    """
    # Determine whether to use Rich
    if use_rich is None:
      use_rich = console is not None

    if use_rich:
      rich_report = self.generate_rich_report()
      if rich_report is not None:
        if console is None:
          from rich.console import Console

          console = Console()
        console.print(rich_report)
        return

    # Fallback to ASCII
    print(self.generate_report())

  # --- Drawing Helpers ---

  def _draw_sparkline(self, data, width):
    if not data:
      return "", 0, 0
    avg_data = [d[2] for d in data]
    min_v, max_v = min(avg_data), max(avg_data)

    work_data = avg_data
    if self.log_scale and min_v > 0:
      lin_w = self.linear_width or 1.0
      work_data = [math.asinh(self._speed_to_sym_log(x) / lin_w) for x in avg_data]

    min_w, max_w = min(work_data), max(work_data)
    span = max_w - min_w if max_w != min_w else 1

    chars = " _.,-¯"
    bucket = max(1, math.ceil(len(work_data) / width))
    line = ""
    for i in range(0, len(work_data), bucket):
      chunk = work_data[i : i + bucket]
      val = sum(chunk) / len(chunk)
      idx = int(((val - min_w) / span) * (len(chars) - 1))
      line += chars[idx]
    return line, min_v, max_v

  def _draw_dual_axis_lines(self, data, width) -> list[str]:
    # Prepare data (avg)
    series = [d[2] for d in data]
    bucket = max(1, math.ceil(len(series) / width))
    resampled = [sum(series[i : i + bucket]) / len(series[i : i + bucket]) for i in range(0, len(series), bucket)]

    lin_w = self.linear_width or 1.0
    scaled = (
      [math.asinh(self._speed_to_sym_log(s) / lin_w) for s in resampled]
      if self.log_scale
      else [max(0, s - 1.0) if s >= 1 else (1.0 / s) - 1.0 for s in resampled]
    )

    # Calculate peaks
    ups = [max(0, x) for x in scaled]
    downs = [abs(min(0, x)) for x in scaled]
    max_up = max(ups) if ups else 0
    max_down = max(downs) if downs else 0

    # Labels
    peak_it = self._sym_log_to_speed(math.sinh(max_up) * lin_w) if self.log_scale else max_up + 1.0
    sb = self._sym_log_to_speed(math.sinh(-max_down) * lin_w) if self.log_scale else 0
    peak_sit = (1.0 / sb) if sb > 0 else (max_down + 1.0)

    # Draw
    rows_up = self._render_bars(ups, max_up, 4, [" ", "▂", "▃", "▄", "▅", "▆", "▇", "█"], inverted=False)
    rows_down = self._render_bars(downs, max_down, 4, [" ", "▔", "▀", "█"], inverted=True)

    lbl_w = max(len(f"{peak_it:.2f}"), len(f"{peak_sit:.2f}"), 10) + 5
    return [
      f"{f'{peak_it:.2f} it/s':>{lbl_w}} | {rows_up[0]}",
      *[f"{'':>{lbl_w}} | {r}" for r in rows_up[1:]],
      f"{'1.00 it/s':>{lbl_w}} |" + "-" * len(rows_up[0]),
      *[f"{'':>{lbl_w}} | {r}" for r in rows_down],
      f"{f'{peak_sit:.2f} s/it':>{lbl_w}} |",
    ]

  def _draw_single_axis_lines(self, data, width, unit) -> list[str]:
    bucket = max(1, math.ceil(len(data) / width))
    resampled = [sum(data[i : i + bucket]) / len(data[i : i + bucket]) for i in range(0, len(data), bucket)]

    lin_w = self.linear_width or 1.0
    draw = [math.asinh(self._speed_to_sym_log(x) / lin_w) for x in resampled] if self.log_scale else resampled

    min_v, max_v = min(draw), max(draw)
    # Real values for labels
    real_min = min(data)
    real_max = max(data)

    span = max_v - min_v if max_v != min_v else 1
    rows = []
    height = 5

    # Normalize 0..1
    norm = [(x - min_v) / span * height for x in draw]
    rendered = self._render_bars(
      norm,
      height,
      height,
      [" ", "▂", "▃", "▄", "▅", "▆", "▇", "█"],
      inverted=False,
      normalize=False,
    )

    lbl_w = max(len(f"{real_max:.2f}"), len(f"{real_min:.2f}"), 5) + len(unit) + 1
    return [
      f"{f'{real_max:.2f} {unit}':>{lbl_w}} | {rendered[0]}",
      *[f"{'':>{lbl_w}} | {r}" for r in rendered[1:-1]],
      f"{f'{real_min:.2f} {unit}':>{lbl_w}} | {rendered[-1]}",
      f"{'':>{lbl_w}} |{'_' * len(rendered[-1])}",
    ]

  def _render_bars(self, data, max_val, height: int, caps: list[str], inverted: bool, normalize=True) -> list[str]:
    rows: list[str] = [""] * height
    for val in data:
      norm = (val / max_val * height) if (normalize and max_val > 0) else val
      full = int(norm)
      frac = norm - full
      cap_idx = int(frac * len(caps))
      if full >= height:
        full, cap_idx = height, 0

      for r in range(height):
        # 0 is top for inverted, bottom for normal
        idx = r if inverted else height - 1 - r
        if idx < full:
          char = "█"
        elif idx == full:
          char = caps[cap_idx]
        else:
          char = " "
        rows[r] += char
    return rows

  def _draw_histogram_lines(self, dist, width):
    min_s, max_s = dist[0][0], dist[-1][0]
    buckets = 6 if self.compact_report else 20

    lin_w = self.linear_width or 1.0
    sym_data = [(self._speed_to_sym_log(d[0]), d[1]) for d in dist] if self.log_scale else dist
    scaled = [(math.asinh(d[0] / lin_w), d[1]) for d in sym_data] if self.log_scale else sym_data

    vals = [x[0] for x in scaled]
    min_v, max_v = min(vals), max(vals)
    if min_v == max_v:
      max_v += 1e-6
    interval = (max_v - min_v) / buckets

    counts = [0] * buckets
    for v, w in scaled:
      idx = min(int((v - min_v) / interval), buckets - 1)
      counts[idx] += w

    lines = []
    max_c = max(counts) if counts else 0

    def get_label(i):
      v_sc = min_v + (i * interval)
      v_real = self._sym_log_to_speed(math.sinh(v_sc) * lin_w) if self.log_scale else v_sc

      if v_real < 0.999:
        return f"{1 / v_real:5.2f} s/it"
      return f"{v_real:5.2f} it/s"

    for i, c in enumerate(counts):
      if c == 0:
        continue
      lbl = get_label(i)
      bar_len = int((c / max_c) * width) if max_c > 0 else 0
      lines.append(f"{lbl:>15} | {'█' * bar_len:<{width}} ({c})")
    return lines

  def _speed_to_sym_log(self, s):
    if s <= 0:
      return -float("inf")
    return (s - 1.0) if s >= 1.0 else -((1.0 / s) - 1.0)

  def _sym_log_to_speed(self, v):
    return (v + 1.0) if v >= 0 else 1.0 / (1.0 - v)


# --- Integrations ---

try:
  from tqdm import tqdm

  class PercentileTQDM(tqdm, Generic[T]):
    """TQDM Frontend for PercentileStats.

    Wraps an iterable with TQDM progress display while tracking percentile statistics.
    Automatically prints analysis report on completion.

    Type Parameter:
        T: The type of items yielded by the iterable.

    Example:
        for item in PercentileTQDM(["a", "b", "c"]):  # item is inferred as str
            process(item)
    """

    def __init__(self, iterable: Iterable[T] | None = None, *args, **kwargs):
      # Extract stats args
      stats_kwargs = {
        k: kwargs.pop(k)
        for k in [
          "window_size",
          "history_limit",
          "tail_size",
          "quantile_range",
          "show_histograms",
          "compact_report",
          "log_scale",
          "linear_width",
          "series_strategy",
          "dist_strategy",
          "smart_threshold",
          "min_interval",
          "sampling_mode",
        ]
        if k in kwargs
      }
      if "bar_format" not in kwargs:
        kwargs["bar_format"] = (
          "{l_bar}{bar}| {n_fmt}/{total_fmt} [{rate_fmt} ({rate_lo}-{rate_hi})] [{elapsed} : {eta_lo} < {remaining} < {eta_hi}]"  # noqa: E501
        )

      self.stats = PercentileStats(**stats_kwargs)
      super().__init__(iterable, *args, **kwargs)
      self.stats.total = self.total

    def update(self, n=1):
      super().update(n)
      self.stats.update(n)

    @property
    def format_dict(self):
      d = super().format_dict
      stats_d = self.stats.get_status_dict()
      d.update(stats_d)
      return d

    def close(self):
      super().close()
      if self.stats.show_histograms and not self.stats.showed_report:
        print(self.stats.generate_report())

  # Try to import tqdm.rich for Rich-styled TQDM
  try:
    from tqdm.rich import tqdm as tqdm_rich

    class PercentileTQDMRich(tqdm_rich, Generic[T]):
      """TQDM with Rich styling and percentile statistics.

      Uses tqdm.rich for Rich-styled progress bars while tracking percentile statistics.
      Automatically prints analysis report on completion.

      Type Parameter:
          T: The type of items yielded by the iterable.

      Example:
          for item in PercentileTQDMRich(["a", "b", "c"]):
              process(item)
      """

      def __init__(self, iterable: Iterable[T] | None = None, *args, **kwargs):
        # Extract stats args
        stats_kwargs = {
          k: kwargs.pop(k)
          for k in [
            "window_size",
            "history_limit",
            "tail_size",
            "quantile_range",
            "show_histograms",
            "compact_report",
            "log_scale",
            "linear_width",
            "series_strategy",
            "dist_strategy",
            "smart_threshold",
            "min_interval",
            "sampling_mode",
          ]
          if k in kwargs
        }

        self.stats = PercentileStats(**stats_kwargs)
        super().__init__(iterable, *args, **kwargs)
        self.stats.total = self.total

      def update(self, n=1):
        super().update(n)
        self.stats.update(n)

      def close(self):
        super().close()
        if self.stats.show_histograms and not self.stats.showed_report:
          print(self.stats.generate_report())

  except ImportError:

    class PercentileTQDMRich:  # type: ignore[no-redef]
      """Placeholder when tqdm.rich is not available."""

      def __init__(self, *args, **kwargs):
        raise ImportError("tqdm.rich is not available.")

except ImportError:

  class PercentileTQDM:  # type: ignore[no-redef]
    """Placeholder when TQDM is not installed."""

    def __init__(self, *args, **kwargs):
      raise ImportError("TQDM is not installed.")

  class PercentileTQDMRich:  # type: ignore[no-redef]
    """Placeholder when TQDM is not installed."""

    def __init__(self, *args, **kwargs):
      raise ImportError("TQDM is not installed.")


try:
  from rich.console import Console
  from rich.progress import Progress, ProgressColumn, SpinnerColumn, Text, TextColumn

  class PercentileRichColumn(ProgressColumn):
    """Rich column that displays (rate_range) [eta_range]."""

    def render(self, task):
      stats = task.fields.get("stats")
      if not stats:
        return Text("")
      d = stats.get_status_dict()
      return Text(
        f"[{d['rate_lo']}-{d['rate_hi']} {d.get('unit_mode', '')}] [{d['eta_lo']} < {d['eta_hi']}]", style="cyan"
      )

  class PercentileRich[T]:
    """Rich Frontend / Context Manager for progress tracking with percentile statistics.

    Type Parameter:
        T: The type of items yielded by the iterable.

    Example:
        # As iterator
        for item in PercentileRich([1, 2, 3]):  # item is inferred as int
            process(item)

        # As context manager with manual updates
        with PercentileRich(items, desc="Processing", console=console) as progress:
            for item in items:
                progress.update(description=f"Processing {item}")
                process(item)
                progress.advance()
    """

    __slots__ = ("iterable", "_console", "total", "desc", "stats", "columns", "progress", "task_id")

    def __init__(
      self,
      iterable: Iterable[T] | None = None,
      total: int | None = None,
      desc: str = "Processing...",
      console: Console | None = None,
      *cols,
      **kwargs,
    ):
      self.iterable = iterable
      self._console = console
      self.total: int | None = total or (len(iterable) if isinstance(iterable, Sized) else None)
      self.desc = desc
      self.stats = PercentileStats(total=self.total, **kwargs)
      self.columns = [SpinnerColumn(), *Progress.get_default_columns(), PercentileRichColumn(), *cols]
      self.progress = Progress(*self.columns, console=console)
      self.task_id = None

    def __enter__(self):
      self.progress.start()
      self.task_id = self.progress.add_task(self.desc, total=self.total, stats=self.stats)
      return self

    def __exit__(self, exc_type, exc_val, exc_tb):
      self.progress.stop()
      if self.stats.show_histograms and not self.stats.showed_report:
        # Use Rich report when we have a console
        self.stats.print_report(console=self._console, use_rich=self._console is not None)

    def __iter__(self) -> Iterator[T]:
      with self:
        if self.iterable:
          for item in self.iterable:
            yield item
            self.update(1)

    def update(self, n: int = 1, description: str | None = None):
      """Update progress by n steps, optionally changing the description."""
      self.stats.update(n)
      self.progress.update(self.task_id, advance=n, stats=self.stats, description=description or self.desc)

    def advance(self, n: int = 1):
      """Advance progress by n steps (alias for update without description change)."""
      self.stats.update(n)
      self.progress.update(self.task_id, advance=n, stats=self.stats)

  def RichTrack[T](
    iterable: Iterable[T],
    description: str = "Processing...",
    *,
    total: int | None = None,
    console: Console | None = None,
    show_histograms: bool = True,
    **stats_kwargs,
  ) -> Iterator[T]:
    """Convenience generator function similar to rich.progress.track().

    Wraps an iterable with Rich progress display and percentile statistics.
    Automatically prints analysis report on completion.

    Type Parameter:
        T: The type of items yielded by the iterable.

    Args:
        iterable: The iterable to track.
        description: Description shown in progress bar.
        total: Override total count (auto-detected from Sized iterables).
        console: Rich Console instance for output.
        show_histograms: Whether to print report on completion.
        **stats_kwargs: Passed to PercentileStats constructor.

    Yields:
        Items from the iterable.

    Example:
        # Simple usage
        for item in RichTrack(items, "Processing..."):
            process(item)

        # Users can alias for drop-in replacement:
        from percentile_bar import RichTrack as track
        for item in track(items):
            process(item)
    """
    wrapper = PercentileRich(
      iterable,
      total=total,
      desc=description,
      console=console,
      show_histograms=show_histograms,
      **stats_kwargs,
    )
    yield from wrapper

except ImportError:

  class PercentileRich:  # type: ignore[no-redef]
    """Placeholder when Rich is not installed."""

    def __init__(self, *args, **kwargs):
      raise ImportError("Rich is not installed.")

  def RichTrack(*args, **kwargs):  # type: ignore[no-redef]  # noqa: N802
    """Placeholder when Rich is not installed."""
    raise ImportError("Rich is not installed.")


class PercentileTracker[T]:
  """Headless wrapper for iteration statistics (no display, just tracking).

  Type Parameter:
      T: The type of items yielded by the iterable.

  Example:
      for item in PercentileTracker(data):
          process(item)
      # Report printed automatically on completion
  """

  __slots__ = ("iterable", "total", "stats")

  def __init__(self, iterable: Iterable[T] | None = None, total: int | None = None, **kwargs):
    self.iterable = iterable
    self.total: int | None = total or (len(iterable) if isinstance(iterable, Sized) else None)
    self.stats = PercentileStats(total=self.total, **kwargs)

  def __iter__(self) -> Iterator[T]:
    if self.iterable is None:
      return
    for item in self.iterable:
      yield item
      self.stats.update(1)
    if self.stats.show_histograms and not self.stats.showed_report:
      print(self.stats.generate_report())


# --- Demo ---


def demo_mode():
  parser = argparse.ArgumentParser(description="Demo for PercentileTQDM")
  parser.add_argument("--frontend", choices=["tqdm", "tqdm-rich", "rich", "silent"], default="tqdm")
  parser.add_argument("--sleep", type=float, default=0.01)
  parser.add_argument("--total", type=int, default=500)
  parser.add_argument("--window", type=int, default=1000)
  parser.add_argument("--history", type=int, default=4000)
  parser.add_argument("--compact", action="store_true")
  parser.add_argument("--tail", type=int, default=100)

  scale_group = parser.add_mutually_exclusive_group()
  scale_group.add_argument("--log", action="store_true", help="Use Asinh scale (Default)")
  scale_group.add_argument("--linear", action="store_true")

  parser.add_argument("--width", type=float, default=None)
  parser.add_argument("--simple", action="store_true")
  parser.add_argument("--series-strat", choices=[SERIES_POOLING, SERIES_LTTB, SERIES_VW], default=SERIES_POOLING)
  parser.add_argument("--dist-strat", choices=[DIST_STRIDE, DIST_POOLING, DIST_VW], default=DIST_STRIDE)
  parser.add_argument("--threshold", type=float, default=2.0)

  args = parser.parse_args()
  use_log = not args.linear

  kwargs = {
    "window_size": args.window,
    "history_limit": args.history,
    "tail_size": args.tail,
    "compact_report": args.compact,
    "log_scale": use_log,
    "linear_width": args.width,
    "series_strategy": args.series_strat,
    "dist_strategy": args.dist_strat,
    "smart_threshold": args.threshold,
    "show_histograms": True,
  }

  print(f"Starting Demo ({args.frontend}): {args.total} items")

  iterator = range(args.total)

  if args.frontend == "rich":
    from rich.console import Console

    wrapper = PercentileRich(iterator, console=Console(), **kwargs)
  elif args.frontend == "tqdm-rich":
    wrapper = PercentileTQDMRich(iterator, **kwargs)
  elif args.frontend == "silent":
    wrapper = PercentileTracker(iterator, **kwargs)
  else:
    wrapper = PercentileTQDM(iterator, **kwargs)

  # Run
  _run_loop(wrapper, args)


def _run_loop(pbar, args):
  for i in pbar:
    sleep = args.sleep
    if args.simple:
      sleep = random.uniform(0, args.sleep * 2)
    else:
      progress = i / args.total
      if progress < 0.2:
        sleep = args.sleep * 2
      elif 0.2 <= progress < 0.3:
        sleep = args.sleep * 20
      elif 0.3 <= progress < 0.35:
        sleep = args.sleep * 0.1
      elif 0.35 <= progress < 0.5:
        sleep = args.sleep
      else:
        sleep = random.uniform(args.sleep, args.sleep * 5)

    # If manual update needed (for silent/tracker without iter)
    # But here we iterate the wrapper which yields items and updates internally
    time.sleep(sleep)


if __name__ == "__main__":
  demo_mode()
