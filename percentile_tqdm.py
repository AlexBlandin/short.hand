#!/usr/bin/env -S uv run -qqs
# /// script
# requires-python = ">=3.13"
# dependencies = [
#   "tqdm",
# ]
# ///
#
"""
What if TQDM told you about what happened?

Copyright 2025 Alex Blandin
"""

import time
import math
import argparse
import random
import bisect
import shutil
import heapq
from collections import deque
from tqdm import tqdm

# Time Series Strategies
SERIES_POOLING = "pooling"
SERIES_LTTB = "lttb"
SERIES_VW = "vw"

# Distribution Strategies
DIST_STRIDE = "stride"
DIST_POOLING = "pooling"
DIST_VW = "vw"


class PercentileTQDM(tqdm):
  def __init__(
    self,
    iterable=None,
    window_size=1000,
    history_limit=4000,
    tail_size=100,
    quantile_range=(0.10, 0.90),
    show_histograms=True,
    compact_report=False,
    log_scale=True,
    linear_width=None,
    series_strategy=SERIES_POOLING,
    dist_strategy=DIST_STRIDE,
    smart_threshold=2.0,
    *args,
    **kwargs,
  ):
    # Default bar format if none provided
    if "bar_format" not in kwargs:
      kwargs["bar_format"] = (
        "{l_bar}{bar}| {n_fmt}/{total_fmt} [{rate_fmt} ({rate_lo}-{rate_hi})] [{elapsed} : {eta_lo} < {remaining} < {eta_hi}]"
      )

    # Initialize custom attributes BEFORE super().__init__
    self.window_size = window_size
    self.history_limit = history_limit
    self.tail_size = tail_size
    self.q_lo, self.q_hi = quantile_range
    self.show_histograms = show_histograms
    self.compact_report = compact_report
    self.log_scale = log_scale
    self.linear_width = linear_width

    self.series_strategy = series_strategy
    self.dist_strategy = dist_strategy
    self.smart_threshold = smart_threshold  # Seconds per iteration threshold

    self._analysis_printed = False

    self.recent_speeds = deque(maxlen=window_size)
    "Sliding window for responsive averaging (jitter)"

    # Time-Series History: Stores tuples of (min, max, avg, weight)
    self.history_series = []
    self.history_timestamps = []

    # Distribution History: Stores tuples of (value, weight)
    # This represents the "Body" of the distribution.
    self.history_dist = []

    # Tail Buffers (Extrema Filtering)
    # tail_min: Max-Heap of the K smallest values (stores -value to emulate max-heap)
    self.tail_min_heap = []
    # tail_max: Min-Heap of the K largest values (stores value)
    self.tail_max_heap = []

    # Global Extrema Tracking (Absolute Truth)
    self.global_min = float("inf")
    self.global_max = float("-inf")

    # Instrumentation / Metadata
    self.total_samples = 0
    self.stride_offset = 0  # Toggles 0/1 for "dithering"

    # Decimation Log: list of (timestamp, type, duration_sec, len_before, len_after, extra_info)
    self.decimation_log = []

    self.last_update_time = time.time()
    self.start_time = time.time()

    super().__init__(iterable, *args, **kwargs)

  def update(self, n=1):
    now = time.time()
    dt = now - self.last_update_time

    super().update(n)

    if dt > 0:
      current_speed = n / dt
      self.recent_speeds.append(current_speed)
      self.last_update_time = now

      # Update Global Extrema
      if current_speed < self.global_min:
        self.global_min = current_speed
      if current_speed > self.global_max:
        self.global_max = current_speed

      self.total_samples += 1

      if not self.history_series or (now - self.history_timestamps[-1] >= self.mininterval):
        # 1. Update Time Series (min, max, avg, weight)
        self.history_series.append((current_speed, current_speed, current_speed, 1))
        self.history_timestamps.append(now)

        # 2. Update Distribution via Tail Filter Flow
        # Flow: Input -> TailMin -> TailMax -> Body
        val_to_max = None

        # Step A: Tail Min (Max-Heap of smallest K)
        # We store -value. "Max" of heap is smallest negative = largest actual value in the small bucket.
        neg_val = -current_speed
        if len(self.tail_min_heap) < self.tail_size:
          heapq.heappush(self.tail_min_heap, neg_val)
          # Nothing evicted yet, flow stops
        else:
          # Push new, pop largest of the smalls
          evicted_neg = heapq.heappushpop(self.tail_min_heap, neg_val)
          val_to_max = -evicted_neg

        # Step B: Tail Max (Min-Heap of largest K)
        # Only proceeds if something fell out of Tail Min (or if Tail Min wasn't relevant)
        # Note: If val_to_max is None, it means x was absorbed by Tail Min.
        val_to_body = None

        if val_to_max is not None:
          if len(self.tail_max_heap) < self.tail_size:
            heapq.heappush(self.tail_max_heap, val_to_max)
          else:
            # Push new, pop smallest of the larges
            val_to_body = heapq.heappushpop(self.tail_max_heap, val_to_max)

        # Step C: Body
        if val_to_body is not None:
          self.history_dist.append((val_to_body, 1))

        # 3. Trigger Decimation if needed
        if len(self.history_series) > self.history_limit:
          self._decimate_series()

        # history_dist grows slower due to tails absorbing data, check independently
        if len(self.history_dist) > self.history_limit:
          self._decimate_dist()

  def _is_slow_mode(self):
    """Check if the process is slow enough to warrant expensive algorithms."""
    if self.smart_threshold <= 0:
      return False
    threshold_speed = 1.0 / self.smart_threshold

    # Check 95th percentile (fastest of the slow?)
    # Calculating full percentile is expensive here.
    # Use Global Min as a conservative proxy: if we never dipped below threshold, we aren't "slow".
    # Or check recent window.
    if self.recent_speeds:
      # Check max of recent (if even the fastest recent is slow, we are slow)
      return max(self.recent_speeds) < threshold_speed
    return self.global_min < threshold_speed

  def _decimate_series(self):
    """Compresses chronological history using selected strategy."""
    t0 = time.perf_counter()
    len_before = len(self.history_series)
    method = self.series_strategy

    # Gating expensive algos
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
    len_after = len(self.history_series)
    self.decimation_log.append((t1, f"Series({method})", t1 - t0, len_before, len_after, ""))

  def _decimate_series_pooling(self):
    """Min-Max-Avg-Weight Pooling."""
    new_data = []
    new_stamps = []

    for i in range(0, len(self.history_series) - 1, 2):
      d1 = self.history_series[i]
      d2 = self.history_series[i + 1]

      # d = (min, max, avg, weight)
      merged_min = min(d1[0], d2[0])
      merged_max = max(d1[1], d2[1])

      w1, w2 = d1[3], d2[3]
      total_w = w1 + w2
      # Weighted Average
      merged_avg = (d1[2] * w1 + d2[2] * w2) / total_w if total_w > 0 else 0

      new_data.append((merged_min, merged_max, merged_avg, total_w))

      t1, t2 = self.history_timestamps[i], self.history_timestamps[i + 1]
      new_stamps.append((t1 * w1 + t2 * w2) / total_w if total_w > 0 else t1)

    if len(self.history_series) % 2:
      new_data.append(self.history_series[-1])
      new_stamps.append(self.history_timestamps[-1])

    self.history_series = new_data
    self.history_timestamps = new_stamps

  def _decimate_series_lttb(self):
    """LTTB Decimation."""
    data = self.history_series
    times = self.history_timestamps
    source_len = len(data)

    if source_len < 4:
      return False  # Need padding

    target_len = source_len // 2
    if target_len < 3:
      return False

    every = (source_len - 2) / (target_len - 2)

    new_data = []
    new_stamps = []

    # Keep first
    new_data.append(data[0])
    new_stamps.append(times[0])

    a = 0

    for i in range(target_len - 2):
      avg_range_start = int((i + 1) * every) + 1
      avg_range_end = int((i + 2) * every) + 1
      avg_range_end = min(avg_range_end, source_len)

      avg_x = 0.0
      avg_y = 0.0
      avg_count = 0

      for j in range(avg_range_start, avg_range_end):
        avg_x += times[j]
        avg_y += data[j][2]
        avg_count += 1

      if avg_count > 0:
        avg_x /= avg_count
        avg_y /= avg_count

      range_start = int(i * every) + 1
      range_end = int((i + 1) * every) + 1
      range_end = min(range_end, source_len)

      point_ax = times[a]
      point_ay = data[a][2]

      max_area = -1.0
      next_a = range_start

      for j in range(range_start, range_end):
        area = abs((point_ax - avg_x) * (data[j][2] - point_ay) - (point_ax - times[j]) * (avg_y - point_ay)) * 0.5
        if area > max_area:
          max_area = area
          next_a = j

      a = next_a
      new_data.append(data[a])
      new_stamps.append(times[a])

    new_data.append(data[-1])
    new_stamps.append(times[-1])

    self.history_series = new_data
    self.history_timestamps = new_stamps
    return True

  def _decimate_series_vw(self):
    """Visvalingam-Whyatt Decimation (Avg component)."""
    data = [d[2] for d in self.history_series]
    times = self.history_timestamps
    n = len(data)
    target = n // 2
    if n < 4:
      return False

    heap = []
    left = list(range(-1, n - 1))
    right = list(range(1, n + 1))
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

    new_series = []
    new_stamps = []
    for i in range(n):
      if valid[i]:
        new_series.append(self.history_series[i])
        new_stamps.append(self.history_timestamps[i])

    self.history_series = new_series
    self.history_timestamps = new_stamps
    return True

  def _decimate_dist(self):
    """Compresses distribution history."""
    t0 = time.perf_counter()
    len_before = len(self.history_dist)
    method = self.dist_strategy

    # Sort Body (value, weight) - Python sorts tuples by element 0 (value) by default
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
    len_after = len(self.history_dist)
    self.decimation_log.append((t1, f"Dist({method})", t1 - t0, len_before, len_after, ""))

  def _decimate_dist_stride(self):
    """Weighted Striding."""
    # (v1, w1), (v2, w2)
    start = self.history_dist[0]
    end = self.history_dist[-1]
    middle = self.history_dist[1:-1]

    new_middle = []
    for i in range(0, len(middle) - 1, 2):
      d1 = middle[i]
      d2 = middle[i + 1]

      # Merge Weight
      w_total = d1[1] + d2[1]
      # Alternate Value
      v_keep = d1[0] if self.stride_offset == 0 else d2[0]

      new_middle.append((v_keep, w_total))

    if len(middle) % 2:
      new_middle.append(middle[-1])

    self.stride_offset = 1 - self.stride_offset
    self.history_dist = [start] + new_middle + [end]

  def _decimate_dist_pooling(self):
    """Weighted Pooling."""
    new_dist = []
    for i in range(0, len(self.history_dist) - 1, 2):
      d1 = self.history_dist[i]
      d2 = self.history_dist[i + 1]
      w_total = d1[1] + d2[1]
      v_avg = (d1[0] * d1[1] + d2[0] * d2[1]) / w_total if w_total > 0 else 0
      new_dist.append((v_avg, w_total))

    if len(self.history_dist) % 2:
      new_dist.append(self.history_dist[-1])

    self.history_dist = new_dist

  def _decimate_dist_vw(self):
    """VW on CDF (Shape preserving)."""
    # 1. Build CDF (cum_weight, value)
    points = []
    cum_w = 0.0
    for v, w in self.history_dist:
      points.append((cum_w, v))
      cum_w += w

    n = len(points)
    target = n // 2
    if n < 4:
      return False

    heap = []
    left = list(range(-1, n - 1))
    right = list(range(1, n + 1))
    valid = [True] * n
    # Store original weights to modify later?
    # Actually we construct new list at end.
    # We need to accumulate dropped weights.
    # To do this simply in one pass, we can assume 'valid' check implies merge.

    # Simple VW logic for removal decision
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

    removed_indices = set()
    removed = 0
    while removed < (n - target) and heap:
      area, idx = heapq.heappop(heap)
      if not valid[idx]:
        continue
      valid[idx] = False
      removed_indices.add(idx)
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

    # Reconstruction with Weight Distribution
    # If point i is removed, its weight (history_dist[i][1]) needs to move.
    # Simple heuristic: Move to nearest neighbor by value index.

    new_dist = []
    pending_weight = 0.0

    for i in range(n):
      val, w = self.history_dist[i]
      if valid[i]:
        # Add any pending weight from removed left neighbors
        # (This implies strictly moving weight right, which is simple and energy preserving)
        # Alternatively, could distribute. Let's strictly accumulate right for O(N).
        new_dist.append((val, w + pending_weight))
        pending_weight = 0.0
      else:
        pending_weight += w

    # If trailing weight, add to last
    if pending_weight > 0 and new_dist:
      last = new_dist[-1]
      new_dist[-1] = (last[0], last[1] + pending_weight)

    self.history_dist = new_dist
    return True

  def _get_weighted_percentile(self, target_q, sorted_samples):
    """
    Calculate percentile from list of (value, weight).
    target_q: 0.0 to 1.0
    """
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

  @property
  def format_dict(self):
    d = super().format_dict
    d.update({"rate_lo": "?", "rate_hi": "?", "eta_lo": "?", "eta_hi": "?"})

    is_finished = d["total"] is not None and d["n"] >= d["total"]

    # Calculate Percentiles
    v_lo, v_hi = 0, 0

    if is_finished:
      # Use Full Global History (Tails + Body)
      # Construct ad-hoc sorted list for calc
      combined = []
      # Add tails (negated min)
      combined.extend([(-x, 1) for x in self.tail_min_heap])
      combined.extend(self.history_dist)
      combined.extend([(x, 1) for x in self.tail_max_heap])
      combined.sort()  # Sort by value

      if combined:
        v_lo = self._get_weighted_percentile(self.q_lo, combined)
        v_hi = self._get_weighted_percentile(self.q_hi, combined)

    elif self.recent_speeds:
      # Use Sliding Window
      sorted_recent = sorted(self.recent_speeds)
      n = len(sorted_recent)
      v_lo = sorted_recent[int(n * self.q_lo)]
      v_hi = sorted_recent[int(n * self.q_hi)]

    if v_hi == 0:
      return d

    if is_finished:
      d["eta_lo"] = "00:00"
      d["eta_hi"] = "00:00"
    else:
      remaining = d["total"] - d["n"] if d["total"] else 0
      if remaining > 0 and v_lo > 0 and v_hi > 0:
        d["eta_lo"] = self.format_interval(remaining / v_hi)
        d["eta_hi"] = self.format_interval(remaining / v_lo)

    main_rate = d.get("rate")
    use_sit_mode = (main_rate < 1) if (main_rate is not None and main_rate > 0) else (v_hi > 0 and v_hi < 1.0)

    d["rate_lo"] = f"{1.0 / v_hi if v_hi > 0 else 0:.2f}" if use_sit_mode else f"{v_lo:.2f}"
    d["rate_hi"] = f"{1.0 / v_lo if v_lo > 0 else 0:.2f}" if use_sit_mode else f"{v_hi:.2f}"
    return d

  def close(self):
    super().close()
    if self.show_histograms and len(self.history_series) > 5 and not self._analysis_printed:
      self._print_analysis()
      self._analysis_printed = True

  # Helpers for Asinh Scale
  def _get_linear_width(self):
    if self.linear_width is not None:
      return self.linear_width
    return 1.0

  def _speed_to_sym_log(self, speed):
    if speed <= 0:
      return -float("inf")
    if speed >= 1.0:
      return speed - 1.0
    else:
      return -((1.0 / speed) - 1.0)

  def _sym_log_to_speed(self, val):
    if val >= 0:
      return val + 1.0
    else:
      return 1.0 / (1.0 - val)

  def _draw_sparkline(self, data, width=60):
    if not data:
      return "", 0, 0
    # Data is list of (min, max, avg, w). Use avg.
    avg_data = [d[2] for d in data]

    min_v, max_v = min(avg_data), max(avg_data)

    if self.log_scale and min_v > 0:
      lin_w = self._get_linear_width()
      working_data = [math.asinh(self._speed_to_sym_log(x) / lin_w) for x in avg_data]
    else:
      working_data = avg_data

    min_w, max_w = min(working_data), max(working_data)
    span = max_w - min_w
    if span == 0:
      span = 1

    bucket_size = max(1, math.ceil(len(working_data) / width))
    resampled = []
    for i in range(0, len(working_data), bucket_size):
      chunk = working_data[i : i + bucket_size]
      resampled.append(sum(chunk) / len(chunk))

    chars = " _.,-¯"
    line = ""
    for val in resampled:
      idx = int(((val - min_w) / span) * (len(chars) - 1))
      line += chars[idx]

    return line, min_v, max_v

  def _draw_dual_axis_chart(self, data, width=60, height_per_side=4, show_range=False):
    if show_range:
      raise NotImplementedError("Candlestick rendering not yet implemented")

    # Data is list of (min, max, avg, w). Use avg.
    series_data = [d[2] for d in data]

    bucket_size = max(1, math.ceil(len(series_data) / width))
    resampled_speed = []
    for i in range(0, len(series_data), bucket_size):
      chunk = series_data[i : i + bucket_size]
      resampled_speed.append(sum(chunk) / len(chunk))

    if self.log_scale:
      lin_w = self._get_linear_width()
      scaled_vals = [math.asinh(self._speed_to_sym_log(s) / lin_w) for s in resampled_speed]
      upper_vals = [max(0, v) for v in scaled_vals]
      lower_vals = [abs(min(0, v)) for v in scaled_vals]

      max_up_scaled = max(upper_vals) if upper_vals else 0
      max_down_scaled = max(lower_vals) if lower_vals else 0

      val_peak_it = self._sym_log_to_speed(math.sinh(max_up_scaled) * lin_w)
      speed_at_bottom = self._sym_log_to_speed(math.sinh(-max_down_scaled) * lin_w)
      val_peak_sit = (1.0 / speed_at_bottom) if speed_at_bottom > 0 else 0

      draw_upper = upper_vals
      draw_lower = lower_vals
      draw_max_up = max_up_scaled
      draw_max_down = max_down_scaled
    else:
      upper_vals = [max(0, s - 1.0) for s in resampled_speed]
      lower_vals = []
      for s in resampled_speed:
        if s > 0 and s < 1.0:
          lower_vals.append((1.0 / s) - 1.0)
        else:
          lower_vals.append(0.0)

      draw_upper = upper_vals
      draw_lower = lower_vals
      draw_max_up = max(upper_vals) if upper_vals else 0
      draw_max_down = max(lower_vals) if lower_vals else 0
      val_peak_it = draw_max_up + 1.0
      val_peak_sit = draw_max_down + 1.0

    rows_up = [""] * height_per_side
    if draw_max_up > 1e-9:
      caps = [" ", "▂", "▃", "▄", "▅", "▆", "▇", "█"]
      for val in draw_upper:
        norm = (val / draw_max_up) * height_per_side
        full_blocks = int(norm)
        fraction = norm - full_blocks
        cap_idx = int(fraction * 8)
        if full_blocks >= height_per_side:
          full_blocks, cap_idx = height_per_side, 0
        for r in range(height_per_side):
          r_from_bottom = height_per_side - 1 - r
          if r_from_bottom < full_blocks:
            rows_up[r] += "█"
          elif r_from_bottom == full_blocks:
            rows_up[r] += caps[cap_idx]
          else:
            rows_up[r] += " "
    else:
      rows_up = [" " * len(resampled_speed)] * height_per_side

    rows_down = [""] * height_per_side
    if draw_max_down > 1e-9:
      hanging_caps = [" ", "▔", "▀", "█"]
      for val in draw_lower:
        norm = (val / draw_max_down) * height_per_side
        full_blocks = int(norm)
        fraction = norm - full_blocks
        cap_idx = int(fraction * 3)
        if full_blocks >= height_per_side:
          full_blocks, cap_idx = height_per_side, 3
        for r in range(height_per_side):
          if r < full_blocks:
            rows_down[r] += "█"
          elif r == full_blocks:
            rows_down[r] += hanging_caps[cap_idx]
          else:
            rows_down[r] += " "
    else:
      rows_down = [" " * len(resampled_speed)] * height_per_side

    return rows_up, rows_down, val_peak_it, val_peak_sit

  def _draw_single_axis_chart(self, data, width=60, height=5, show_range=False):
    if show_range:
      raise NotImplementedError("Candlestick rendering not yet implemented")

    if not data:
      return "", 0, 0

    # data is list of tuples (MMOF) or floats
    if isinstance(data[0], tuple):
      # Use Avg
      series_data = [d[2] for d in data]
    else:
      series_data = data

    bucket_size = max(1, math.ceil(len(series_data) / width))
    resampled = []
    for i in range(0, len(series_data), bucket_size):
      chunk = series_data[i : i + bucket_size]
      resampled.append(sum(chunk) / len(chunk))

    if self.log_scale:
      lin_w = self._get_linear_width()
      draw_data = [math.asinh(self._speed_to_sym_log(x) / lin_w) for x in resampled]
      min_draw = min(draw_data)
      max_draw = max(draw_data)
      min_val_disp = self._sym_log_to_speed(math.sinh(min_draw) * lin_w)
      max_val_disp = self._sym_log_to_speed(math.sinh(max_draw) * lin_w)
    else:
      draw_data = resampled
      min_draw = min(draw_data)
      max_draw = max(draw_data)
      min_val_disp = min_draw
      max_val_disp = max_draw

    span = max_draw - min_draw
    if span == 0:
      span = 1
    caps = [" ", "▂", "▃", "▄", "▅", "▆", "▇", "█"]
    rows = [""] * height
    for val in draw_data:
      norm = ((val - min_draw) / span) * height
      full = int(norm)
      cap = int((norm - full) * 8)
      if full >= height:
        full, cap = height, 0
      for r in range(height):
        rfb = height - 1 - r
        if rfb < full:
          rows[r] += "█"
        elif rfb == full:
          rows[r] += caps[cap]
        else:
          rows[r] += " "

    return "\n".join(rows), min_val_disp, max_val_disp

  def _print_analysis(self):
    # Construct final distribution view
    # 1. Start with Body
    final_dist = list(self.history_dist)
    # 2. Add Tails (with weight 1)
    final_dist.extend([(-x, 1) for x in self.tail_min_heap])
    final_dist.extend([(x, 1) for x in self.tail_max_heap])

    # Sort for histogram
    final_dist.sort()

    # Determine Terminal Width
    try:
      term_cols, _ = shutil.get_terminal_size(fallback=(80, 24))
    except:
      term_cols = 80

    # Leave room for labels
    chart_width = max(40, term_cols - 30)
    bar_width = min(60, term_cols - 25)

    count = self.total_samples
    info_str = [f"{count} samples"]

    if len(self.history_series) > 0:
      info_str.append(f"(Compression: {count / len(self.history_series):.1f}x)")

    # Internal Stats Instrumentation
    if self.decimation_log:
      n_dec_types = {}
      for dec_t in {x[1] for x in self.decimation_log}:
        n_dec_types[dec_t] = [x for x in self.decimation_log if dec_t == x[1]]

      # Just print all distinct types found
      stats_strs = []
      for dt, logs in n_dec_types.items():
        n = len(logs)
        t_total = sum(x[2] for x in logs) * 1000
        t_avg = t_total / n
        stats_strs.append(f"{dt}: {n}x, {t_total:.2f}ms (Avg {t_avg:.3f})")

      info_str.append(f"[{', '.join(stats_strs)}]")

    print(*info_str)

    min_s_series = self.global_min
    max_s_series = self.global_max

    if self.compact_report:
      line, _, _ = self._draw_sparkline(self.history_series, width=chart_width)
      print(f"Speed: {min_s_series:.2f} [{line}] {max_s_series:.2f} it/s")
    else:
      print(f"Speed over Time (Left=Start, Log/Asinh Scale):" if self.log_scale else f"Speed over Time (Left=Start):")

      if min_s_series < 1.0 and max_s_series > 1.0:  # Both s/it and it/s
        up_rows, down_rows, peak_it, peak_sit = self._draw_dual_axis_chart(self.history_series, width=chart_width)

        # Dynamic Padding
        lbl_w = max(len(f"{peak_it:.2f}"), len(f"{peak_sit:.2f}"), 10) + 5  # +5 for units

        print(f"{f'{peak_it:.2f} it/s':>{lbl_w}} | {up_rows[0]}")
        for r in up_rows[1:]:
          print(f"{'':>{lbl_w}} | {r}")
        print(f"{'1.00 it/s':>{lbl_w}} |" + "-" * len(up_rows[0]))
        for r in down_rows:
          print(f"{'':>{lbl_w}} | {r}")
        print(f"{f'{peak_sit:.2f} s/it':>{lbl_w}} |")

      else:  # Single Axis
        if max_s_series < 1.0 and max_s_series > 0:
          # Slow Mode: Invert to s/it
          # Extract Avgs and Invert
          # Note: history_series contains tuples (min, max, avg, w)
          samples = [1.0 / d[2] for d in self.history_series if d[2] > 0]
          unit = "s/it"
        else:
          samples = self.history_series  # contains tuples
          unit = "it/s"

        chart, min_v, max_v = self._draw_single_axis_chart(samples, width=chart_width)

        lbl_w = max(len(f"{max_v:.2f}"), len(f"{min_v:.2f}"), 5) + len(unit) + 1

        rows = chart.split("\n")
        print(f"{f'{max_v:.2f} {unit}':>{lbl_w}} | {rows[0]}")
        for r in rows[1:-1]:
          print(f"{'':>{lbl_w}} | {r}")
        print(f"{f'{min_v:.2f} {unit}':>{lbl_w}} | {rows[-1]}")
        print(f"{'':>{lbl_w}} |{'_' * len(rows[-1])}")

    if not self.compact_report:
      print()
      print(f"Speed Distribution (Log/Asinh Scale):" if self.log_scale else "Speed Distribution:")

    if not final_dist:
      return

    # Use values for range
    min_s = final_dist[0][0]
    max_s = final_dist[-1][0]

    buckets = 6 if self.compact_report else 20

    if self.log_scale:
      lin_w = self._get_linear_width()
      # (val, weight) tuples
      sym_data = [(self._speed_to_sym_log(d[0]), d[1]) for d in final_dist]
      scaled_data = [(math.asinh(d[0] / lin_w), d[1]) for d in sym_data]

      min_scaled = min(d[0] for d in scaled_data)
      max_scaled = max(d[0] for d in scaled_data)
      if min_scaled == max_scaled:
        max_scaled += 1e-6

      interval = (max_scaled - min_scaled) / buckets
      counts = [0] * buckets
      for v, w in scaled_data:
        idx = int((v - min_scaled) / interval)
        idx = min(idx, buckets - 1)
        counts[idx] += w  # Aggregate weights!

      def get_label(i):
        val_scaled = min_scaled + (i * interval)
        val_sym = math.sinh(val_scaled) * lin_w
        speed = self._sym_log_to_speed(val_sym)
        if speed < 0.999:
          return f"{1 / speed:5.2f} s/it"
        return f"{speed:5.2f} it/s"

    else:
      interval = (max_s - min_s) / buckets
      if interval == 0:
        interval = 1
      counts = [0] * buckets
      for v, w in final_dist:
        idx = int((v - min_s) / interval)
        idx = min(idx, buckets - 1)
        counts[idx] += w

      def get_label(i):
        val = min_s + (i * interval)
        if val < 0.999 and val > 0:
          return f"{1 / val:5.2f} s/it"
        return f"{val:5.2f}+ it/s"

    max_count = max(counts) if counts else 0
    block_char = "█"

    for i, count in enumerate(counts):
      if count == 0:
        continue
      label = get_label(i)
      bar_len = int((count / max_count) * bar_width) if max_count > 0 else 0
      bar = block_char * bar_len
      print(f"{label:>15} | {bar:<{bar_width}} ({count})")


def demo_mode():
  "Integrated Demo Mode."
  parser = argparse.ArgumentParser(description="Demo for PercentileTQDM")
  parser.add_argument("--sleep", type=float, default=0.01, help="How long to sleep on average")
  parser.add_argument("--total", type=int, default=500, help="Total items to simulate")
  parser.add_argument("--window", type=int, default=1000, help="Sliding window size")
  parser.add_argument("--history", type=int, default=4000, help="How much history to keep")
  parser.add_argument("--compact", action="store_true", help="Use compact report mode")
  parser.add_argument("--seed", action="store_true", help="Use fixed random seed (42)")
  parser.add_argument("--tail", type=int, default=100, help="Tail buffer size")

  # Mutually Exclusive Group for Scale
  scale_group = parser.add_mutually_exclusive_group()
  scale_group.add_argument("--log", action="store_true", help="Use Asinh (Symmetric Log) scale (Default)")
  scale_group.add_argument("--linear", action="store_true", help="Use Linear scale")

  parser.add_argument("--width", type=float, default=None, help="Linear width for Asinh scale")
  parser.add_argument("--simple", action="store_true", help="Demo with simple random noise rather than a pattern")

  # Strategies
  parser.add_argument("--series-strat", choices=[SERIES_POOLING, SERIES_LTTB, SERIES_VW], default=SERIES_POOLING)
  parser.add_argument("--dist-strat", choices=[DIST_STRIDE, DIST_POOLING, DIST_VW], default=DIST_STRIDE)
  parser.add_argument("--threshold", type=float, default=2.0, help="Threshold (s/it) for expensive algorithms")

  args = parser.parse_args()
  if args.seed:
    random.seed(42)

  use_log = True
  if args.linear:
    use_log = False

  print(f"Starting Demo: {args.total} items (Log: {use_log}, Series: {args.series_strat}, Dist: {args.dist_strat})")

  with PercentileTQDM(
    range(args.total),
    window_size=args.window,
    history_limit=args.history,
    tail_size=args.tail,
    compact_report=args.compact,
    log_scale=use_log,
    linear_width=args.width,
    series_strategy=args.series_strat,
    dist_strategy=args.dist_strat,
    smart_threshold=args.threshold,
  ) as pbar:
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
      time.sleep(sleep)


if __name__ == "__main__":
  demo_mode()
