from __future__ import annotations
from typing import Dict, List, Tuple, Optional
import numpy as np
from collections import defaultdict

def _build_frame_to_sorted_ranges(
    time_frame_index_array_input: np.ndarray,
    distance_array_input: np.ndarray
) -> Dict[int, np.ndarray]:
    """同帧测距升序，便于区间查询。"""
    frame_to_list: Dict[int, List[float]] = defaultdict(list)
    for f, r in zip(time_frame_index_array_input.astype(int),
                    distance_array_input.astype(float)):
        frame_to_list[int(f)].append(float(r))
    frame_to_sorted: Dict[int, np.ndarray] = {}
    for f, lst in frame_to_list.items():
        arr = np.asarray(lst, dtype=float)
        arr.sort()
        frame_to_sorted[f] = arr
    return frame_to_sorted

def default_distance_piecewise_rules_relaxed() -> List[Tuple[float, float, float, int]]:
    return [
        (50.0,   200.0, 0.6, 13),
        (200.0,  450.0, 0.8, 11),
        (450.0,  800.0, 1.0, 9),
        (800.0, 1200.0, 1.3, 7),
        (1200.0, 1700.0, 1.4, 6),
        (1700.0, 2500.0, 1.5, 5),
    ]

def _lookup_piecewise(distance_value: float,
                      rules: List[Tuple[float, float, float, int]]
                      ) -> Tuple[float, int]:
    for dmin, dmax, bsz, mocc in rules:
        if dmin <= distance_value < dmax:
            return float(bsz), int(mocc)
    if distance_value < rules[0][0]:
        return float(rules[0][2]), int(rules[0][3])
    return float(rules[-1][2]), int(rules[-1][3])

def _vote_with_piecewise(
    time_frame_index_array_input: np.ndarray,
    distance_array_input: np.ndarray,
    window_half_frames_input: int,
    piecewise_rules_input: Optional[List[Tuple[float, float, float, int]]] = None,
    support_frame_to_sorted_input: Optional[Dict[int, np.ndarray]] = None,
    bin_relax_scale_input: float = 1.20,  # 可按需设为 1.0 以消除放宽
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计票规则（与 temporal_occurrence_voting_filter 尽量一致）：
      - 在 [ti - W, ti + W] 的时间窗内逐帧统计；
      - 每一帧内，对目标点 ri 的对称区间 [ri - 0.5*bin_size, ri + 0.5*bin_size]，
        统计该帧中落入区间的“所有”点数（允许同帧多票）并累加；
      - 每个点的阈值 min_occ 由分段规则 piecewise_rules 决定。

    返回：
      votes_output:  每个点累计到的票数（同帧可多票）
      min_occ_per_point_output: 每个点对应的最小阈值（来自分段规则）
    用法提示（与 scheme C 几乎等价的设置）：
      - 若要模拟 scheme C 的“同箱±1”，令 piecewise_rules 单段覆盖全距域，
        其 base_bin = 3*Δr、min_occ = M，且将 bin_relax_scale_input 设为 1.0。
    """
    # 基本准备
    frames = np.asarray(time_frame_index_array_input).astype(int, copy=False)
    ranges = np.asarray(distance_array_input, dtype=float, copy=False)
    n = frames.size

    rules = piecewise_rules_input if piecewise_rules_input is not None \
            else default_distance_piecewise_rules_relaxed()

    votes_output = np.zeros(n, dtype=int)
    min_occ_per_point_output = np.zeros(n, dtype=int)

    # 支持集：按帧保存“已排序的距离数组”，便于二分计数
    frame_to_sorted = _build_frame_to_sorted_ranges(frames, ranges)

    fmin, fmax = int(frames.min()), int(frames.max())

    for i in range(n):
        ti = int(frames[i])
        ri = float(ranges[i])

        # 非数直接跳过（保持默认票数=0与阈值=0）
        if not np.isfinite(ri):
            continue

        base_bin, min_occ = _lookup_piecewise(ri, rules)
        bin_size = float(base_bin) * float(bin_relax_scale_input)
        half = 0.5 * bin_size
        left, right = ri - half, ri + half

        cnt = 0
        t_start = ti - int(window_half_frames_input)
        t_end   = ti + int(window_half_frames_input)

        # 时间窗逐帧统计；同帧内“多票累计”
        for tf in range(t_start, t_end + 1):
            if tf < fmin or tf > fmax:
                continue
            arr = frame_to_sorted.get(int(tf))
            if arr is None or arr.size == 0:
                continue

            # arr 升序；用二分统计 [left, right] 命中个数（同帧可多票）
            lo = np.searchsorted(arr, left, side="left")
            hi = np.searchsorted(arr, right, side="right")
            in_count = hi - lo
            if in_count > 0:
                cnt += int(in_count)

        votes_output[i] = cnt
        min_occ_per_point_output[i] = int(min_occ)

    return votes_output, min_occ_per_point_output

def temporal_occurrence_voting_filter(
    time_frame_indices_input: np.ndarray,
    distance_values_input: np.ndarray,
    window_half_frames_input: int = 60,       # W仿真实验使用50 实际参考自适应滤波函数所在文件青岛100 或者 上海80
    bin_size_meters_input: float = 0.6,       # Δr
    min_occurrences_input: int = 12,           # M
    bin_relax_scale_input: float = 3.5    # scale
) -> Tuple[np.ndarray, np.ndarray]:
    frames = np.asarray(time_frame_indices_input).astype(int, copy=False)
    ranges = np.asarray(distance_values_input, dtype=float, copy=False)
    if frames.size == 0:
        return frames, ranges

    base_bin = float(bin_size_meters_input)   # 原来是 (3.0*Δr)/scale
    rules = [(-np.inf, np.inf, base_bin, int(min_occurrences_input))]

    votes, mins = _vote_with_piecewise(
        time_frame_index_array_input=frames,
        distance_array_input=ranges,
        window_half_frames_input=window_half_frames_input,
        piecewise_rules_input=rules,
        support_frame_to_sorted_input=None,
        bin_relax_scale_input=bin_relax_scale_input
    )
    kept = (votes >= mins)
    return frames[kept], ranges[kept]