"""
12기 1조 3주차 스터디 실습 — 로봇 배터리 수명 예측기 (Starter)
1~21차시 총정리 통합 실습 (Pandas + 선형회귀선 + JSON 저장)

※ 개발이 처음이어도 괜찮습니다!
   각 단계의 [힌트]를 보면서 TODO 부분만 천천히 채워 보세요.
   (스터디 시간에는 Step 1~2를 함께 풀고, Step 3~4는 과제로 이어갑니다.)
"""

import json
from pathlib import Path
import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def setup_korean_font() -> None:
    """Mac / Windows 환경에 맞춰 한글 폰트를 설정합니다."""
    sns.set_theme(style="whitegrid")
    font_name = "AppleGothic" if platform.system() == "Darwin" else "Malgun Gothic"
    plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# Step 1. 로봇 주행 데이터(DataFrame) 만들기 (4차시 + 18차시)
# ============================================================
def load_robot_battery_data() -> pd.DataFrame:
    """
    로봇의 누적 주행 시간(hours)과 남은 배터리 잔량(battery_pct) 표를 만듭니다.
    """
    data = {
        "hours": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0],
        "battery_pct": [94, 86, 80, 71, 66, 57, 52, 43, 37, 29, 23, 15],
    }
    return pd.DataFrame(data)


# ============================================================
# Step 2. 선형회귀선 수식(기울기 W, 절편 b) 구하고 예측하기 (19차시)
# ============================================================
def fit_linear_regression(df: pd.DataFrame) -> dict:
    """
    주행 시간(x)에 따른 배터리 잔량(y)의 선형회귀식 y = W*x + b 와 결정계수 R²를 구합니다.

    [힌트]
    1. x = df["hours"].to_numpy()
       y = df["battery_pct"].to_numpy()
    2. w, b = np.polyfit(x, y, 1)   # 1차 직선(선형회귀선)의 기울기 W, 절편 b 계산
    3. r = np.corrcoef(x, y)[0, 1]  # 상관계수 r
       r_squared = r ** 2           # 결정계수 R² (1에 가까울수록 직선 설명력이 높음)
    4. 아래 형식의 딕셔너리를 반환하세요:
       {"slope": float(w), "intercept": float(b), "r_squared": float(r_squared)}
    """
    # TODO: 위 힌트를 참고해 5~6줄로 구현해 보세요.
    raise NotImplementedError("Step 2를 구현해 주세요.")


def predict_battery(hours: float, model_info: dict) -> float:
    """
    구한 회귀식(y = W*x + b)으로 특정 주행 시간 뒤의 배터리 잔량을 예측합니다.

    [힌트]
    - return model_info["slope"] * hours + model_info["intercept"]
    """
    # TODO: 1줄로 예측값을 반환해 보세요.
    raise NotImplementedError("predict_battery를 구현해 주세요.")


# ============================================================
# Step 3. (도전 과제) 20차시 선형회귀선 그래프 저장하기 (20차시)
# ============================================================
def save_regression_plot(df: pd.DataFrame, model_info: dict, output_path: Path) -> None:
    """
    Seaborn으로 산점도 + 선형회귀선 + 95% 신뢰구간 그래프를 그려 PNG로 저장합니다.

    [힌트]
    1. setup_korean_font() 호출
    2. g = sns.lmplot(data=df, x="hours", y="battery_pct", height=5, aspect=1.3)
    3. g.fig.suptitle(f"로봇 주행 시간 vs 배터리 잔량 (R² = {model_info['r_squared']:.3f})", y=1.02)
    4. g.set_axis_labels("누적 주행 시간 (시간)", "남은 배터리 (%)")
    5. g.savefig(output_path, dpi=150, bbox_inches="tight")
    6. plt.close("all")
    """
    # TODO: 위 힌트를 참고해 선형회귀선 그래프를 저장해 보세요.
    raise NotImplementedError("Step 3을 구현해 주세요.")


# ============================================================
# Step 4. (도전 과제) 분석 결과를 JSON 파일로 저장하기 (21차시)
# ============================================================
def save_summary_json(model_info: dict, pred_4_5h: float, output_path: Path) -> None:
    """
    회귀 분석 결과와 예측값을 보기 좋은 JSON 파일로 저장합니다.

    [힌트]
    1. summary = {
           "formula": f"y = {model_info['slope']:.2f}x + {model_info['intercept']:.2f}",
           "slope_per_hour": round(model_info["slope"], 2),
           "intercept": round(model_info["intercept"], 2),
           "r_squared": round(model_info["r_squared"], 4),
           "predicted_battery_at_4_5h": round(pred_4_5h, 1),
       }
    2. with output_path.open("w", encoding="utf-8") as f:
           json.dump(summary, f, ensure_ascii=False, indent=2)
    """
    # TODO: 위 힌트를 참고해 JSON 파일로 저장해 보세요.
    raise NotImplementedError("Step 4를 구현해 주세요.")


if __name__ == "__main__":
    base_dir = Path(__file__).parent
    df = load_robot_battery_data()

    model_info = fit_linear_regression(df)
    print(
        f"선형회귀식: y = {model_info['slope']:.2f}x + {model_info['intercept']:.2f} "
        f"(R² = {model_info['r_squared']:.4f})"
    )

    pred_4_5 = predict_battery(4.5, model_info)
    print(f"4.5시간 주행 시 예상 배터리 잔량: {pred_4_5:.1f}%")

    # 배터리 20% 도달 예상 시간 계산: 20 = W*x + b → x = (20 - b) / W
    safe_hours = (20 - model_info["intercept"]) / model_info["slope"]
    print(f"배터리 20%(충전 복귀 기준) 도달 예상 시간: 약 {safe_hours:.1f}시간")

    save_regression_plot(df, model_info, base_dir / "robot_battery_lmplot.png")
    save_summary_json(model_info, pred_4_5, base_dir / "robot_battery_summary.json")
    print("그래프 및 JSON 리포트 저장 완료!")
