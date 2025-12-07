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


class PercentileTQDM(tqdm):
  def __init__(
    self,
    iterable=None,
    window_size=1000,
    history_limit=4000,
    quantile_range=(0.10, 0.90),
    show_histograms=True,
    compact_report=False,
    log_scale=False,
    linear_width=None,
    enable_vw=False,
    vw_threshold=2.0,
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
    self.q_lo, self.q_hi = quantile_range
    self.show_histograms = show_histograms
    self.compact_report = compact_report
    self.log_scale = log_scale
    self.linear_width = linear_width
    self.enable_vw = enable_vw
    self.vw_threshold = vw_threshold  # Threshold in s/it (e.g., 2.0 s/it = 0.5 it/s)
    self._analysis_printed = False

    self.recent_speeds = deque(maxlen=window_size)
    "Sliding window for responsive averaging (jitter)"

    # Time-Series History: Stores tuples of (min, max, avg)
    self.history_series = []
    self.history_timestamps = []

    # Distribution History: Append-only, sorted only on decimation/close
    self.history_dist = []

    # Global Extrema Tracking (Ground Truth)
    self.global_min = float("inf")
    self.global_max = float("-inf")

    # Instrumentation / Metadata
    self.total_samples = 0
    self.stride_offset = 0  # Toggles 0/1 for dithering
    self.n_compactions = 0
    self.n_vw_compactions = 0
    self.decimation_times = []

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
        # Store as (min, max, avg) tuple for Min-Max-Avg Pooling
        self.history_series.append((current_speed, current_speed, current_speed))
        self.history_timestamps.append(now)

        # Lazy Append for Distribution
        self.history_dist.append(current_speed)

        if len(self.history_series) > self.history_limit:
          self._decimate_series()
          self._decimate_dist()

  def _decimate_series(self):
    """
    Compresses chronological history.
    Strategy: Min-Max-Avg Pooling (or VW if enabled and slow).
    """
    t0 = time.perf_counter()
    self.n_compactions += 1

    # Check if we should use Visvalingam-Whyatt
    # Trigger only if enabled AND the run contains slow segments (global min speed < 1/threshold)
    threshold_speed = 1.0 / self.vw_threshold if self.vw_threshold > 0 else 0
    is_vw = self.enable_vw and self.global_min < threshold_speed

    if is_vw:
      self.n_vw_compactions += 1
      self._decimate_series_vw()
    else:
      self._decimate_series_pooling()

    t1 = time.perf_counter()
    self.decimation_times.append(t1 - t0)

  def _decimate_series_pooling(self):
    """Standard Min-Max-Avg Pooling: Merge adjacent pairs."""
    new_data = []
    new_stamps = []

    # Pairwise merge
    for i in range(0, len(self.history_series) - 1, 2):
      d1 = self.history_series[i]
      d2 = self.history_series[i + 1]

      # d = (min, max, avg)
      merged_min = min(d1[0], d2[0])
      merged_max = max(d1[1], d2[1])
      merged_avg = (d1[2] + d2[2]) / 2  # Average of averages

      new_data.append((merged_min, merged_max, merged_avg))
      new_stamps.append((self.history_timestamps[i] + self.history_timestamps[i + 1]) / 2)

    if len(self.history_series) % 2:
      new_data.append(self.history_series[-1])
      new_stamps.append(self.history_timestamps[-1])

    self.history_series = new_data
    self.history_timestamps = new_stamps

  def _decimate_series_vw(self):
    """
    Visvalingam-Whyatt Decimation.
    Reduces points by removing those with the smallest effective triangular area.
    Operates on the 'avg' component of the history tuples.
    """
    # 1. Prepare Data
    data = [d[2] for d in self.history_series]  # Extract Avgs
    times = self.history_timestamps
    n = len(data)
    target = n // 2

    if n < 3:
      return  # Cannot decimate triangle

    # 2. Calculate initial areas
    # area = 0.5 * |x1(y2-y3) + x2(y3-y1) + x3(y1-y2)|
    # We use time as x, speed as y.
    heap = []

    # Store points as a doubly linked list in an array for O(1) neighbor lookup
    # left[i], right[i]
    left = list(range(-1, n - 1))
    right = list(range(1, n + 1))
    # valid flags
    valid = [True] * n

    def calc_area(i):
      l, r = left[i], right[i]
      if l == -1 or r == n:
        return float("inf")  # Keep endpoints

      t1, v1 = times[l], data[l]
      t2, v2 = times[i], data[i]
      t3, v3 = times[r], data[r]

      return 0.5 * abs(t1 * (v2 - v3) + t2 * (v3 - v1) + t3 * (v1 - v2))

    for i in range(n):
      area = calc_area(i)
      heapq.heappush(heap, (area, i))

    # 3. Decimate
    removed_count = 0
    while removed_count < (n - target):
      area, idx = heapq.heappop(heap)

      if not valid[idx]:
        continue  # Already removed (lazy delete)

      # Remove idx
      valid[idx] = False
      removed_count += 1

      l, r = left[idx], right[idx]

      # Update neighbors
      if l != -1:
        right[l] = r
        # Re-calculate area for l and push
        new_area = calc_area(l)
        heapq.heappush(heap, (new_area, l))

      if r != n:
        left[r] = l
        # Re-calculate area for r and push
        new_area = calc_area(r)
        heapq.heappush(heap, (new_area, r))

    # 4. Reconstruct
    new_series = []
    new_stamps = []
    for i in range(n):
      if valid[i]:
        new_series.append(self.history_series[i])
        new_stamps.append(self.history_timestamps[i])

    self.history_series = new_series
    self.history_timestamps = new_stamps

  def _decimate_dist(self):
    """
    Compresses distribution history.
    Strategy: Sort -> Keep Ends -> Stride Middle (Alternating Offset).
    """
    self.history_dist.sort()

    if len(self.history_dist) < 3:
      return

    # Keep exact extrema
    start_val = self.history_dist[0]
    end_val = self.history_dist[-1]

    # Stride the middle
    middle = self.history_dist[1:-1]

    # Alternate offset (0 or 1) to prevent systematic aliasing
    strided_middle = middle[self.stride_offset :: 2]
    self.stride_offset = 1 - self.stride_offset  # Toggle

    self.history_dist = [start_val] + strided_middle + [end_val]

  @property
  def format_dict(self):
    d = super().format_dict
    d.update({"rate_lo": "?", "rate_hi": "?", "eta_lo": "?", "eta_hi": "?"})

    is_finished = d["total"] is not None and d["n"] >= d["total"]

    # If finished, ensure we use the sorted global history for final accuracy
    if is_finished and self.history_dist:
      # Ensure it's sorted (since we use lazy sort)
      self.history_dist.sort()
      samples = self.history_dist
    else:
      samples = sorted(self.recent_speeds)

    if len(samples) < 3:
      return d

    n_samples = len(samples)
    v_lo = samples[int(n_samples * self.q_lo)]
    v_hi = samples[int(n_samples * self.q_hi)]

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
    # Data is list of (min, max, avg) tuples. Use avg.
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

    # Data is list of (min, max, avg). Use avg.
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

    # data can be list of floats (if inverted in slow mode) or list of tuples
    if isinstance(data[0], tuple):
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
    # Prepare Data: Inject global extrema to ensure range is accurate
    # We do this on a copy to avoid mutating the live history if we were still running (though we are closed)
    display_dist = list(self.history_dist)
    if self.total_samples > 0:
      display_dist.append(self.global_min)
      display_dist.append(self.global_max)
    display_dist.sort()

    # Determine Terminal Width
    try:
      term_cols, _ = shutil.get_terminal_size(fallback=(80, 24))
    except:
      term_cols = 80

    # Calculate chart width (leave room for labels ~30 chars)
    chart_width = max(40, term_cols - 30)

    count = self.total_samples
    info_str = (
      f"{count} samples (Compression: {count / len(self.history_series):.1f}x)"
      if len(self.history_series) > 0
      else f"{count} samples"
    )
    if self.log_scale:
      info_str += " [Log/Asinh]"

    # Internal Stats Instrumentation
    if self.n_compactions > 0:
      avg_time = (sum(self.decimation_times) / len(self.decimation_times)) * 1000
      total_time = sum(self.decimation_times) * 1000
      info_str += f"\n[Internal] Compactions: {self.n_compactions} (VW: {self.n_vw_compactions}) | Overhead: {total_time:.2f}ms (Avg: {avg_time:.3f}ms)"

    print(f"\n{info_str}")

    min_s_series = self.global_min
    max_s_series = self.global_max

    if self.compact_report:
      line, _, _ = self._draw_sparkline(self.history_series, width=chart_width)
      print(f"Speed: {min_s_series:.2f} [{line}] {max_s_series:.2f} it/s")
    else:
      print(f"Speed over Time (Left=Start):")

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
      print(f"\nSpeed Distribution:")

    if not display_dist:
      return

    min_s = display_dist[0]
    max_s = display_dist[-1]

    buckets = 6 if self.compact_report else 20

    if self.log_scale:
      lin_w = self._get_linear_width()
      sym_data = [self._speed_to_sym_log(s) for s in display_dist]
      scaled_data = [math.asinh(v / lin_w) for v in sym_data]
      min_scaled = min(scaled_data)
      max_scaled = max(scaled_data)
      if min_scaled == max_scaled:
        max_scaled += 1e-6

      interval = (max_scaled - min_scaled) / buckets
      counts = [0] * buckets
      for val in scaled_data:
        idx = int((val - min_scaled) / interval)
        idx = min(idx, buckets - 1)
        counts[idx] += 1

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
      for s in display_dist:
        idx = int((s - min_s) / interval)
        idx = min(idx, buckets - 1)
        counts[idx] += 1

      def get_label(i):
        val = min_s + (i * interval)
        if val < 0.999 and val > 0:
          return f"{1 / val:5.2f} s/it"
        return f"{val:5.2f}+ it/s"

    max_count = max(counts)
    block_char = "█"

    # Dynamic Bar Width
    bar_width = min(60, term_cols - 25)

    for i, count in enumerate(counts):
      if count == 0:
        continue
      label = get_label(i)
      bar_len = int((count / max_count) * bar_width)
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
  parser.add_argument("--log", action="store_true", help="Use Asinh (Symmetric Log) scale")
  parser.add_argument("--width", type=float, default=None, help="Linear width for Asinh scale")
  parser.add_argument("--simple", action="store_true", help="Use simple random noise")
  parser.add_argument("--vw", action="store_true", help="Enable Visvalingam-Whyatt decimation")
  parser.add_argument("--threshold", type=float, default=2.0, help="Threshold (s/it) for Visvalingam-Whyatt decimation")
  args = parser.parse_args()

  print(f"Starting Demo: {args.total} items (Log: {args.log}, VW: {args.vw}, Avg. Sleep: {args.sleep}s)")

  with PercentileTQDM(
    range(args.total),
    window_size=args.window,
    history_limit=args.history,
    compact_report=args.compact,
    log_scale=args.log,
    linear_width=args.width,
    enable_vw=args.vw,
    vw_threshold=args.threshold,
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
          sleep = random.uniform(args.sleep, args.sleep * 10)
      time.sleep(sleep)


if __name__ == "__main__":
  demo_mode()
