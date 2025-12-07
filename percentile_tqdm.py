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
from collections import deque
from tqdm import tqdm


class PercentileTQDM(tqdm):
  def __init__(
    self,
    iterable=None,
    window_size=1000,
    quantile_range=(0.10, 0.90),
    show_histograms=True,
    compact_report=False,
    log_scale=False,
    linear_width=None,
    history_limit=4000,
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
    self.q_lo, self.q_hi = quantile_range
    self.show_histograms = show_histograms
    self.compact_report = compact_report
    self.log_scale = log_scale
    self.linear_width = linear_width
    self.history_limit = history_limit
    self._analysis_printed = False

    self.recent_speeds = deque(maxlen=window_size)
    "Sliding window for responsive averaging (jitter)"

    self.history_series = []
    "Chronological Time-Series History"
    self.history_timestamps = []

    self.history_dist = []
    "Sorted Distribution History"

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

      if not self.history_series or (now - self.history_timestamps[-1] >= self.mininterval):
        self.history_series.append(current_speed)
        self.history_timestamps.append(now)
        bisect.insort(self.history_dist, current_speed)

        if len(self.history_series) > self.history_limit:
          self._decimate_series()
          self._decimate_dist()

  def _decimate_series(self):
    """
    Compresses chronological history by averaging adjacent time points.
    Reduces size by half.
    """
    new_speeds = []
    new_stamps = []
    for i in range(0, len(self.history_series) - 1, 2):
      new_speeds.append((self.history_series[i] + self.history_series[i + 1]) / 2)
      new_stamps.append((self.history_timestamps[i] + self.history_timestamps[i + 1]) / 2)

    if len(self.history_series) % 2:  # Keep to an even length
      new_speeds.append(self.history_series[-1])
      new_stamps.append(self.history_timestamps[-1])

    self.history_series = new_speeds
    self.history_timestamps = new_stamps

  def _decimate_dist(self):
    """
    Compresses distribution history by averaging adjacent sorted values.
    Since self.history_dist is already sorted, adjacent items are the
    most similar in value. Merging them preserves the 'clumps' (modes)
    of the distribution better than merging arbitrary time points.
    """
    new_dist = [(self.history_dist[i] + self.history_dist[i + 1]) / 2 for i in range(0, len(self.history_dist) - 1, 2)]

    if len(self.history_dist) % 2:
      new_dist.append(self.history_dist[-1])  # Keep to an even length

    self.history_dist = new_dist

  @property
  def format_dict(self):
    d = super().format_dict
    d.update({"rate_lo": "?", "rate_hi": "?", "eta_lo": "?", "eta_hi": "?"})

    is_finished = d["total"] is not None and d["n"] >= d["total"]
    samples = self.history_dist if is_finished else sorted(self.recent_speeds)
    "Either the distribution history or a sliding window."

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

    # For s/it, invert speeds: High Speed = Low Time, Low Speed = High Time
    d["rate_lo"] = f"{1.0 / v_hi if v_hi > 0 else 0:.2f}" if use_sit_mode else f"{v_lo:.2f}"
    d["rate_hi"] = f"{1.0 / v_lo if v_lo > 0 else 0:.2f}" if use_sit_mode else f"{v_hi:.2f}"
    return d

  def close(self):
    super().close()
    if self.show_histograms and len(self.history_series) > 5 and not self._analysis_printed:
      self._print_analysis()
      self._analysis_printed = True

  # Helpers for Asinh Scale (the sym-log approach used here)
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
    min_v, max_v = min(data), max(data)

    if self.log_scale and min_v > 0:
      lin_w = self._get_linear_width()
      working_data = [math.asinh(self._speed_to_sym_log(x) / lin_w) for x in data]
    else:
      working_data = data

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

  def _draw_dual_axis_chart(self, data, width=60, height_per_side=4):
    bucket_size = max(1, math.ceil(len(data) / width))
    resampled_speed = []
    for i in range(0, len(data), bucket_size):
      chunk = data[i : i + bucket_size]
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

  def _draw_single_axis_chart(self, data, height=5, width=60):
    if not data:
      return "", 0, 0
    bucket_size = max(1, math.ceil(len(data) / width))
    resampled = []
    for i in range(0, len(data), bucket_size):
      chunk = data[i : i + bucket_size]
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
    count = len(self.history_series)
    print(f"\n{count} samples (Logarithmic/Asinh Scale)" if self.log_scale else f"\n{count} samples")

    min_s_series = min(self.history_series)
    max_s_series = max(self.history_series)
    if self.compact_report:
      line, _, _ = self._draw_sparkline(self.history_series)
      print(f"Speed: {min_s_series:.1f} [{line}] {max_s_series:.1f} it/s")
    else:
      print(f"Speed over Time (Left=Start):")

      if min_s_series < 1.0 and max_s_series > 1.0:  # Both s/it and it/s
        up_rows, down_rows, peak_it, peak_sit = self._draw_dual_axis_chart(self.history_series)
        print(f"{peak_it:8.2f} it/s | {up_rows[0]}")
        for r in up_rows[1:]:
          print(f"              | {r}")
        print(f"{'1.00 it/s':>13} |" + "-" * len(up_rows[0]))
        for r in down_rows:
          print(f"              | {r}")
        print(f"{peak_sit:8.2f} s/it |")
      else:  # Either s/it or it/s
        if max_s_series < 1.0 and max_s_series > 0:
          samples = [1.0 / s for s in self.history_series if s > 0]
          unit = "s/it"
        else:
          samples = self.history_series
          unit = "it/s"
        chart, min_v, max_v = self._draw_single_axis_chart(samples)
        rows = chart.split("\n")
        print(f"{max_v:8.2f} {unit} | {rows[0]}")
        for r in rows[1:-1]:
          print(f"              | {r}")
        print(f"{min_v:8.2f} {unit} | {rows[-1]}")
        print(f"              |{'_' * len(rows[-1])}")

    if not self.compact_report:
      print(f"\nSpeed Distribution:")

    if not self.history_dist:
      return

    min_s = self.history_dist[0]
    max_s = self.history_dist[-1]

    buckets = 6 if self.compact_report else 20

    if self.log_scale:
      lin_w = self._get_linear_width()
      sym_data = [self._speed_to_sym_log(s) for s in self.history_dist]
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
      for s in self.history_dist:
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

    for i, count in enumerate(counts):
      if count == 0:
        continue
      label = get_label(i)
      width = 20 if self.compact_report else 40
      bar_len = int((count / max_count) * width)
      bar = block_char * bar_len
      print(f"{label:>12} | {bar:<41} ({count})")


def demo_mode():
  "Integrated Demo Mode."
  parser = argparse.ArgumentParser(description="Demo for PercentileTQDM")
  parser.add_argument("--sleep", type=float, default=0.01, help="Total items to simulate")
  parser.add_argument("--total", type=int, default=500, help="Total items to simulate")
  parser.add_argument("--compact", action="store_true", help="Use compact report mode")
  parser.add_argument("--log", action="store_true", help="Use Asinh (Symmetric Log) scale")
  parser.add_argument("--width", type=float, default=None, help="Linear width for Asinh scale")
  parser.add_argument("--simple", action="store_true", help="Use simple random noise")
  args = parser.parse_args()

  print(f"Starting Demo: {args.total} items (Log/Asinh: {args.log}, Avg. Sleep: {args.sleep}s)")

  with PercentileTQDM(
    range(args.total),
    compact_report=args.compact,
    log_scale=args.log,
    linear_width=args.width,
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
