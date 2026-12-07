"""
12기 1조 3주차 스터디 — 20차시 선형회귀선(lmplot) 시각화 데모 스크립트
실행하면 스터디 자료에 포함된 3개의 설명용 그래프 PNG를 생성합니다.

생성 파일:
1. regression_concept.png   : 선형회귀선의 원리 (기울기 W, 절편 b, 잔차, 예측)
2. regression_examples.png  : 일상 예시 3가지 비교 (양의 상관 / 음의 상관 / 비선형 주의)
3. iris_lmplot.png          : 20차시 수업 핵심 — Iris 데이터 lmplot (전체 vs 품종별 hue)
"""

from pathlib import Path
import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def setup_korean_font() -> None:
    """Mac / Windows 환경에 맞춰 한글 폰트와 마이너스 기호를 설정합니다."""
    sns.set_theme(style="whitegrid")
    font_name = "AppleGothic" if platform.system() == "Darwin" else "Malgun Gothic"
    plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False


def create_concept_plot(output_dir: Path) -> None:
    """1. 선형회귀선 원리 (기울기 W, 절편 b, 잔차(오차), 새 값 예측) 시각화"""
    study_hours = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
    scores = np.array([25, 38, 42, 56, 61, 74, 78, 92], dtype=float)

    # 최소제곱법(OLS)으로 최적의 기울기(W)와 절편(b) 계산
    w, b = np.polyfit(study_hours, scores, 1)
    y_pred = w * study_hours + b

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)

    # 신뢰구간 + 회귀선 (seaborn regplot)
    sns.regplot(
        x=study_hours,
        y=scores,
        ax=ax,
        color="#2563EB",
        scatter_kws={"s": 70, "zorder": 4, "label": "실제 학생 점수 (관측값)"},
        line_kws={"linewidth": 2.5, "label": f"선형회귀선: y = {w:.1f}x + {b:.1f}"},
    )

    # 잔차(실제값 - 예측값) 빨간 점선으로 표시
    for i, (x, y, yp) in enumerate(zip(study_hours, scores, y_pred)):
        ax.plot(
            [x, x],
            [y, yp],
            color="#EF4444",
            linestyle="--",
            linewidth=1.5,
            zorder=3,
            label="잔차(Residual = 실제값 - 예측값)" if i == 0 else None,
        )

    # 새로운 값(6.5시간) 예측 표시
    new_x = 6.5
    new_y = w * new_x + b
    ax.scatter([new_x], [new_y], color="#10B981", s=130, marker="*", zorder=5, label=f"새 예측 (6.5시간 → 약 {new_y:.1f}점)")
    ax.annotate(
        f"6.5시간 공부하면?\n약 {new_y:.1f}점 예측!",
        xy=(new_x, new_y),
        xytext=(4.3, 86),
        fontsize=10,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ECFDF5", edgecolor="#10B981"),
        arrowprops=dict(arrowstyle="->", color="#10B981", lw=1.8),
    )

    # 잔차 설명 화살표 (x=3 지점)
    ax.annotate(
        "잔차(오차)\n이 빨간 선들의 제곱 합이\n최소가 되도록 직선을 그음!",
        xy=(3.0, (scores[2] + y_pred[2]) / 2),
        xytext=(0.7, 66),
        fontsize=9.5,
        color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF2F2", edgecolor="#EF4444"),
        arrowprops=dict(arrowstyle="->", color="#EF4444", lw=1.5),
    )

    ax.set_title("선형회귀선(Linear Regression Line)의 원리: 공부 시간 vs 시험 점수", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("공부 시간 (x, 독립변수)", fontsize=11)
    ax.set_ylabel("시험 점수 (y, 종속변수)", fontsize=11)
    ax.set_xlim(0.3, 8.7)
    ax.set_ylim(15, 102)
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(output_dir / "regression_concept.png")
    plt.close(fig)


def create_examples_plot(output_dir: Path) -> None:
    """2. 일상 예시 3가지 비교 (양의 상관 / 음의 상관 / 비선형 주의)"""
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)

    # 예시 1: 양의 상관관계 (기온 vs 아이스 아메리카노 판매량)
    temp = np.linspace(18, 35, 18)
    coffee_sales = 12 * temp - 150 + rng.normal(0, 14, size=temp.size)
    w1, b1 = np.polyfit(temp, coffee_sales, 1)
    r2_1 = np.corrcoef(temp, coffee_sales)[0, 1] ** 2

    sns.regplot(x=temp, y=coffee_sales, ax=axes[0], color="#EA580C", scatter_kws={"s": 45})
    axes[0].set_title(f"① 양의 상관 (W = +{w1:.1f}, R² = {r2_1:.2f})\n기온 ↑ → 아이스 아메리카노 판매량 ↑", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("낮 최고 기온 (°C)")
    axes[0].set_ylabel("일 판매량 (잔)")

    # 예시 2: 음의 상관관계 (로봇 주행 시간 vs 배터리 잔량)
    drive_hours = np.linspace(0.5, 6.0, 16)
    battery = 100 - 14.5 * drive_hours + rng.normal(0, 3.2, size=drive_hours.size)
    battery = np.clip(battery, 5, 100)
    w2, b2 = np.polyfit(drive_hours, battery, 1)
    r2_2 = np.corrcoef(drive_hours, battery)[0, 1] ** 2

    sns.regplot(x=drive_hours, y=battery, ax=axes[1], color="#2563EB", scatter_kws={"s": 45})
    axes[1].set_title(f"② 음의 상관 (W = {w2:.1f}, R² = {r2_2:.2f})\n로봇 주행 시간 ↑ → 배터리 잔량 ↓", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("로봇 누적 주행 시간 (시간)")
    axes[1].set_ylabel("남은 배터리 (%)")

    # 예시 3: 선형회귀가 안 맞는 경우 (커피 잔 수 vs 집중력 - 곡선형)
    cups = np.linspace(0, 8, 18)
    focus = -3.8 * (cups - 3.2) ** 2 + 88 + rng.normal(0, 4.5, size=cups.size)
    r2_3 = np.corrcoef(cups, focus)[0, 1] ** 2

    sns.regplot(x=cups, y=focus, ax=axes[2], color="#DC2626", scatter_kws={"s": 45})
    axes[2].set_title(f"③ 주의! 비선형 데이터 (R² = {r2_3:.2f})\n커피 잔 수 vs 집중력 (직선 예측 실패!)", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("하루 커피 섭취량 (잔)")
    axes[2].set_ylabel("집중력 점수 (점)")

    fig.suptitle("선형회귀선 직관 비교: 잘 맞는 경우(①, ②) vs 안 맞는 경우(③)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "regression_examples.png", bbox_inches="tight")
    plt.close(fig)


def load_iris_dataframe() -> pd.DataFrame:
    """오프라인 환경에서도 동작하도록 scikit-learn 내장 Iris 데이터를 불러옵니다."""
    from sklearn.datasets import load_iris

    raw = load_iris()
    df = pd.DataFrame(
        raw.data,
        columns=["sepal_length", "sepal_width", "petal_length", "petal_width"],
    )
    df["species"] = [raw.target_names[i] for i in raw.target]
    return df


def create_iris_lmplot(output_dir: Path) -> None:
    """3. 20차시 수업 핵심: Iris 데이터 꽃잎 길이 vs 너비 (전체 vs 품종별 비교)"""
    iris = load_iris_dataframe()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=150)

    # 왼쪽: 전체 데이터에 선형회귀선 1개 그리기 (20차시 기본 예제)
    sns.regplot(
        data=iris,
        x="petal_length",
        y="petal_width",
        ax=axes[0],
        color="#4F46E5",
        scatter_kws={"alpha": 0.75, "s": 45},
    )
    axes[0].set_title("① 전체 데이터 회귀선 (20차시 기본)\nsns.lmplot(x='petal_length', y='petal_width', data=iris)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("꽃잎 길이 (petal_length, cm)")
    axes[0].set_ylabel("꽃잎 너비 (petal_width, cm)")

    # 오른쪽: 품종(hue='species')별로 회귀선 따로 그리기
    palette = {"setosa": "#10B981", "versicolor": "#F59E0B", "virginica": "#6366F1"}
    for species, group in iris.groupby("species"):
        sns.regplot(
            data=group,
            x="petal_length",
            y="petal_width",
            ax=axes[1],
            color=palette[species],
            label=species,
            scatter_kws={"alpha": 0.75, "s": 45},
        )
    axes[1].set_title("② 품종별 회귀선 분리 (hue='species' 추가)\n품종마다 기울기·신뢰구간(음영) 폭이 다름!", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("꽃잎 길이 (petal_length, cm)")
    axes[1].set_ylabel("꽃잎 너비 (petal_width, cm)")
    axes[1].legend(title="붓꽃 품종 (species)")

    fig.suptitle("20차시 Seaborn 선형회귀선(lmplot) 실습 비교 — Iris 데이터셋", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "iris_lmplot.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    setup_korean_font()
    out_dir = Path(__file__).parent
    create_concept_plot(out_dir)
    create_examples_plot(out_dir)
    create_iris_lmplot(out_dir)
    print(f"3개 그래프 생성 완료: {out_dir}")
