"""
12기 1조 2주차 스터디 실습 - 로봇 센서 로그 분석기 (Starter)
1~18차시 복습 + 실무 파이썬 패턴 통합 실습

※ 개발이 처음이어도 괜찮습니다!
   각 단계의 [힌트]를 보면서 TODO 부분만 천천히 채워 보세요.
   (스터디 시간에는 Step 1~2를 함께 풀고, Step 3~4는 과제로 이어갑니다.)
"""

from collections import defaultdict
from dataclasses import dataclass
import logging
from pathlib import Path
import platform
import re

import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

# 로그 한 줄 예시: [14:00:01] LIDAR_01 dist=2.45m status=OK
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
# Step 1. 파일에서 유효한 줄만 한 줄씩 읽기 (12차시 + 15차시)
# ============================================================
def stream_log_lines(log_path: Path):
    """
    빈 줄과 주석(#으로 시작하는 줄)을 제외하고 한 줄씩 돌려줍니다.

    [힌트]
    1. with log_path.open("r", encoding="utf-8") as f: 로 파일 열기
    2. for line in f: 로 한 줄씩 읽기
    3. stripped = line.strip() 으로 앞뒤 공백/줄바꿈 제거
    4. if stripped and not stripped.startswith("#"): 일 때 yield stripped
    """
    # TODO: 위 힌트를 참고해 4~5줄로 구현해 보세요.
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                yield stripped
    # raise NotImplementedError("Step 1을 구현해 주세요.")


# ============================================================
# Step 2. 정규표현식 + 예외처리로 파싱하기 (13차시 + 14차시)
# ============================================================
def parse_logs(log_path: Path):
    """
    로그 파일을 읽어서 (정상 SensorReading 리스트, 무시한 불량 줄 개수)를 반환합니다.

    [힌트]
    1. for line in stream_log_lines(log_path): 로 한 줄씩 가져오기
    2. match = LOG_PATTERN.search(line)
       - match가 None이면(형식 불일치) logging.warning(...) 출력 후 skipped += 1, continue
    3. info = match.groupdict() 로 딕셔너리 꺼내기
       - info["time"], info["sensor"], info["dist"], info["status"] 사용 가능
    4. try: 블록 안에서 dist = float(info["dist"]) 변환
       - 만약 dist < 0 이면 raise ValueError("음수 거리") 발생시키기
       except ValueError as e: 에서 logging.warning(...) 출력 후 skipped += 1, continue
    5. 정상 데이터는 SensorReading(...)으로 만들어 readings.append(...) 하기
    """
    readings = []
    skipped = 0

    # TODO: 위 힌트를 참고해 구현해 보세요.
    for line in stream_log_lines(log_path):
        match = LOG_PATTERN.search(line)
        if not match:
            logging.warning("형식 불일치 로그 무시: %s", line)
            skipped += 1
            continue

        info = match.groupdict()
        try:
            dist = float(info["dist"])

        except:


    raise NotImplementedError("Step 2를 구현해 주세요.")


# ============================================================
# Step 3. 센서별 NumPy 통계 & 위험 구간(< 0.5m) 집계 (18차시)
# ============================================================
def analyze_by_sensor(readings, danger_threshold=0.5):
    """
    센서별로 거리 값을 모아 평균, 최소, 최대, 위험 횟수를 계산합니다.

    [힌트]
    1. grouped는 이미 {"LIDAR_01": [2.45, 1.92, ...], "ULTRA_01": [...]} 형태로 묶여 있습니다.
    2. for sensor_id, values in grouped.items(): 로 순회하며
       arr = np.array(values, dtype=float) 로 NumPy 배열 생성
    3. summary[sensor_id]에 아래 5개 값을 딕셔너리로 저장:
       - "count": arr.size
       - "mean": arr.mean()
       - "min": arr.min()
       - "max": arr.max()
       - "danger_count": np.sum(arr < danger_threshold)
    """
    grouped = defaultdict(list)
    for r in readings:
        grouped[r.sensor_id].append(r.distance)

    summary = {}
    # TODO: 위 힌트를 참고해 summary를 채우고 return summary 하세요.
    raise NotImplementedError("Step 3을 구현해 주세요.")


# ============================================================
# Step 4. (도전 과제) Matplotlib 그래프 그리기 & 저장 (18차시)
# ============================================================
def plot_sensor_distances(readings, output_path: Path, danger_threshold=0.5):
    """
    센서별 거리 변화를 선 그래프로 그리고 PNG 이미지로 저장합니다.

    [힌트]
    1. 센서별로 거리 리스트를 묶은 뒤, 각각 plt.plot(range(1, len(values) + 1), values, marker="o", label=sensor_id)
    2. 위험 기준선 추가: plt.axhline(danger_threshold, color="red", linestyle="--", label="위험 기준")
    3. plt.title(...), plt.xlabel(...), plt.ylabel(...), plt.legend() 설정
    4. plt.savefig(output_path) 로 저장 후 plt.close()
    """
    plt.rcParams["font.family"] = (
        "AppleGothic" if platform.system() == "Darwin" else "Malgun Gothic"
    )
    plt.rcParams["axes.unicode_minus"] = False

    # TODO: 위 힌트를 참고해 그래프를 저장해 보세요.
    raise NotImplementedError("Step 4를 구현해 주세요.")


if __name__ == "__main__":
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
