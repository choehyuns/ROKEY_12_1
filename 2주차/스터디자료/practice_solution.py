"""
12기 1조 2주차 스터디 실습 - 로봇 센서 로그 분석기 (Solution)
1~18차시 복습 + 실무 파이썬 패턴 통합 모범 답안
"""

from collections import defaultdict, deque
from dataclasses import dataclass
import logging
from pathlib import Path
import platform
import re
from typing import Iterator

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

# 로그 형식 예시: [14:00:01] LIDAR_01 dist=2.45m status=OK
LOG_PATTERN = re.compile(
    r"\[(?P<time>\d{2}:\d{2}:\d{2})\]\s+"
    r"(?P<sensor>\w+)\s+dist=(?P<dist>-?\d+(?:\.\d+)?)m\s+status=(?P<status>\w+)"
)


@dataclass
class SensorReading:
    timestamp: str
    sensor_id: str
    distance: float
    status: str


# ============================================================
# Step 1. 제너레이터로 로그 파일 한 줄씩 읽기 (12차시 + 15차시)
# ============================================================
def stream_log_lines(log_path: Path) -> Iterator[str]:
    """빈 줄과 주석(#으로 시작)을 제외하고 한 줄씩 yield 합니다."""
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                yield stripped


# ============================================================
# Step 2. 정규표현식 + 예외처리로 파싱하기 (13차시 + 14차시)
# ============================================================
def parse_logs(log_path: Path) -> tuple[list[SensorReading], int]:
    """정상 SensorReading 리스트와 무시된 불량 줄 개수를 반환합니다."""
    readings: list[SensorReading] = []
    skipped = 0

    for line in stream_log_lines(log_path):
        match = LOG_PATTERN.search(line)
        if not match:
            logging.warning("형식 불일치 로그 무시: %s", line)
            skipped += 1
            continue

        info = match.groupdict()
        try:
            dist = float(info["dist"])
            if dist < 0:
                raise ValueError(f"음수 거리 값: {dist}")
        except ValueError as e:
            logging.warning("잘못된 거리 값 무시 (%s): %s", line, e)
            skipped += 1
            continue

        readings.append(
            SensorReading(
                timestamp=info["time"],
                sensor_id=info["sensor"],
                distance=dist,
                status=info["status"],
            )
        )

    return readings, skipped


# ============================================================
# Step 3. 센서별 NumPy 통계 & 위험 구간(< 0.5m) 집계 (18차시)
# ============================================================
def analyze_by_sensor(
    readings: list[SensorReading],
    danger_threshold: float = 0.5,
) -> dict[str, dict[str, float]]:
    """센서별 거리 통계를 NumPy 벡터 연산으로 계산합니다."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for r in readings:
        grouped[r.sensor_id].append(r.distance)

    summary: dict[str, dict[str, float]] = {}
    for sensor_id, values in grouped.items():
        arr = np.array(values, dtype=float)
        summary[sensor_id] = {
            "count": float(arr.size),
            "mean": float(arr.mean()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "danger_count": float(np.sum(arr < danger_threshold)),
        }
    return summary


# ============================================================
# Step 4. Matplotlib 시각화 & 파일 저장 (18차시)
# ============================================================
def plot_sensor_distances(
    readings: list[SensorReading],
    output_path: Path,
    danger_threshold: float = 0.5,
) -> None:
    """센서별 거리 변화를 선 그래프로 그리고 PNG로 저장합니다."""
    plt.rcParams["font.family"] = (
        "AppleGothic" if platform.system() == "Darwin" else "Malgun Gothic"
    )
    plt.rcParams["axes.unicode_minus"] = False

    grouped: dict[str, list[float]] = defaultdict(list)
    for r in readings:
        grouped[r.sensor_id].append(r.distance)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for sensor_id, values in grouped.items():
        ax.plot(range(1, len(values) + 1), values, marker="o", label=sensor_id)

    ax.axhline(
        danger_threshold,
        color="red",
        linestyle="--",
        label=f"위험 기준 ({danger_threshold}m)",
    )
    ax.set_title("로봇 센서별 측정 거리 추이")
    ax.set_xlabel("측정 순번")
    ax.set_ylabel("거리 (m)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ============================================================
# 보너스 (도전 과제 참고): deque + set 기반 BFS 최단 경로 탐색
# ============================================================
def bfs_shortest_path(
    grid: list[list[int]],
    start: tuple[int, int],
    goal: tuple[int, int],
) -> int:
    """0=길, 1=벽인 격자에서 start → goal 최단 이동 거리를 반환합니다. (불가 시 -1)"""
    rows, cols = len(grid), len(grid[0])
    queue = deque([(start[0], start[1], 0)])
    visited = {start}

    while queue:
        r, c, dist = queue.popleft()
        if (r, c) == goal:
            return dist
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if (
                0 <= nr < rows
                and 0 <= nc < cols
                and grid[nr][nc] == 0
                and (nr, nc) not in visited
            ):
                visited.add((nr, nc))
                queue.append((nr, nc, dist + 1))
    return -1


if __name__ == "__main__":
    # GUI 창이 없는 환경에서도 저장만 안전하게 수행하도록 백엔드 설정 가능
    matplotlib.use("Agg")

    base_dir = Path(__file__).parent
    sample_log = base_dir / "sample_sensor_log.txt"

    readings, skipped = parse_logs(sample_log)
    logging.info("파싱 완료: 정상 %d건, 불량 %d건", len(readings), skipped)

    stats = analyze_by_sensor(readings)
    for sensor_id, info in stats.items():
        print(
            f"[{sensor_id}] 건수={int(info['count'])} | "
            f"평균={info['mean']:.2f}m | 최소={info['min']:.2f}m | "
            f"최대={info['max']:.2f}m | 위험(<0.5m)={int(info['danger_count'])}회"
        )

    report_img = base_dir / "sensor_report.png"
    plot_sensor_distances(readings, report_img)
    logging.info("그래프 저장 완료: %s", report_img)

    # 보너스 BFS 실행 예시 (17차시 미로 지도와 동일)
    maze = [
        [0, 1, 1, 1, 1, 1],
        [0, 1, 0, 0, 0, 1],
        [0, 1, 0, 1, 0, 1],
        [0, 1, 0, 1, 0, 0],
        [0, 0, 0, 1, 1, 0],
        [1, 1, 1, 1, 1, 0],
    ]
    shortest = bfs_shortest_path(maze, (0, 0), (5, 5))
    logging.info("보너스 BFS 최단 이동 거리: %d칸", shortest)
