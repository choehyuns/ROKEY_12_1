"""
12기 1조 4주차 스터디 — AI 컴퓨터비전(1~17차시) 핵심 개념 시각화 스크립트
실행하면 스터디 자료에 포함된 3개의 설명용 그래프 PNG를 생성합니다.

생성 파일:
1. double_softmax_trap.png   : 왜 CrossEntropyLoss 앞에 Softmax를 또 넣으면 안 될까? (이중 Softmax 함정)
2. overfitting_diagnosis.png : Train/Val Loss 그래프로 보는 학습 상태 3가지(과소적합 / 최적 / 과적합)
3. cnn_shape_flow.png        : OpenCV vs PyTorch 축 순서 & CIFAR-10 CNN 텐서 Shape 변화 흐름도
"""

from pathlib import Path
import platform

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def setup_korean_font() -> None:
    """Mac / Windows 환경에 맞춰 한글 폰트와 마이너스 기호를 설정합니다."""
    plt.style.use("seaborn-v0_8-whitegrid")
    font_name = "AppleGothic" if platform.system() == "Darwin" else "Malgun Gothic"
    plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def create_double_softmax_plot(output_dir: Path) -> None:
    """1. CrossEntropyLoss에 Softmax를 중복 적용했을 때 생기는 문제 시각화"""
    classes = ["고양이 (정답)", "강아지", "자동차"]
    logits = np.array([3.5, 0.5, -0.5])  # 모델이 자신 있게 '고양이'를 맞춘 상태

    probs_once = softmax(logits)         # 정상: CrossEntropyLoss 내부에서 1번만 Softmax
    probs_twice = softmax(probs_once)    # 실수: 모델에서 Softmax + CE 내부에서 또 Softmax

    ce_loss_once = -np.log(probs_once[0])
    ce_loss_twice = -np.log(probs_twice[0])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)
    colors_ok = ["#2563EB", "#94A3B8", "#94A3B8"]
    colors_bad = ["#EF4444", "#FCA5A5", "#FCA5A5"]

    # 왼쪽: 정상 (Logits -> CrossEntropyLoss)
    bars1 = axes[0].bar(classes, probs_once, color=colors_ok, width=0.55, edgecolor="#1E3A8A", linewidth=1.2)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_title(
        f"[O] 정상: Logits → CrossEntropyLoss\n(Softmax 1회 적용 | Loss = {ce_loss_once:.3f})",
        fontsize=11.5,
        fontweight="bold",
        color="#1D4ED8",
        pad=10,
    )
    axes[0].set_ylabel("모델이 예측한 확률", fontsize=10.5)
    for bar, val in zip(bars1, probs_once):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.03,
            f"{val * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    axes[0].annotate(
        f"정답 확률 {probs_once[0] * 100:.1f}%!\nLoss가 거의 0으로 깔끔하게 수렴",
        xy=(0, probs_once[0]),
        xytext=(0.75, 0.78),
        fontsize=9.5,
        color="#1E40AF",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#EFF6FF", edgecolor="#3B82F6"),
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.6),
    )

    # 오른쪽: 실수 (Softmax -> CrossEntropyLoss = 이중 Softmax)
    bars2 = axes[1].bar(classes, probs_twice, color=colors_bad, width=0.55, edgecolor="#991B1B", linewidth=1.2)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_title(
        f"[X] 실수: Softmax → CrossEntropyLoss\n(Softmax 2회 적용! | Loss = {ce_loss_twice:.3f})",
        fontsize=11.5,
        fontweight="bold",
        color="#B91C1C",
        pad=10,
    )
    axes[1].set_ylabel("CE 내부에서 다시 계산된 확률", fontsize=10.5)
    for bar, val in zip(bars2, probs_twice):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.03,
            f"{val * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    axes[1].annotate(
        f"이미 맞췄는데 확률이 {probs_twice[0] * 100:.1f}%로 뭉개짐!\n최대로 맞춰도 Loss가 0.55 밑으로 못 내려감",
        xy=(0, probs_twice[0]),
        xytext=(0.45, 0.80),
        fontsize=9.5,
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF2F2", edgecolor="#EF4444"),
        arrowprops=dict(arrowstyle="->", color="#EF4444", lw=1.6),
    )

    fig.suptitle(
        "입문자 단골 함정 #1: CrossEntropyLoss 앞에 Softmax를 또 넣으면 생기는 일",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_dir / "double_softmax_trap.png")
    plt.close(fig)


def create_overfitting_plot(output_dir: Path) -> None:
    """2. Train Loss vs Val Loss 그래프로 보는 학습 상태 3가지 & 처방전"""
    epochs = np.arange(1, 31)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), dpi=150)

    # (1) 과소적합 (Underfitting)
    train_under = 1.6 - 0.35 * (1 - np.exp(-epochs / 12))
    val_under = 1.7 - 0.32 * (1 - np.exp(-epochs / 12))
    axes[0].plot(epochs, train_under, color="#2563EB", lw=2.3, label="Train Loss")
    axes[0].plot(epochs, val_under, color="#F59E0B", lw=2.3, linestyle="--", label="Val Loss")
    axes[0].set_title("① 과소적합 (Underfitting)\n둘 다 높고 잘 안 내려감", fontsize=11, fontweight="bold", color="#B45309")
    axes[0].set_ylim(0, 2.0)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (낮을수록 좋음)")
    axes[0].legend(loc="lower left", frameon=True)
    axes[0].text(
        19.5, 0.58,
        "처방:\n• 모델 더 깊게/크게\n• Epoch 늘리기\n• Learning Rate 점검",
        ha="center", va="center", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFFBEB", edgecolor="#F59E0B"),
    )

    # (2) 적절한 학습 (Good Fit)
    train_good = 0.20 + 1.45 * np.exp(-epochs / 6.5)
    val_good = 0.28 + 1.45 * np.exp(-epochs / 7.0)
    axes[1].plot(epochs, train_good, color="#2563EB", lw=2.3, label="Train Loss")
    axes[1].plot(epochs, val_good, color="#10B981", lw=2.3, linestyle="--", label="Val Loss")
    axes[1].set_title("② 적절한 학습 (Good Fit)\n둘 다 나란히 낮게 수렴", fontsize=11, fontweight="bold", color="#047857")
    axes[1].set_ylim(0, 2.0)
    axes[1].set_xlabel("Epoch")
    axes[1].legend(loc="upper right", frameon=True)
    axes[1].text(
        16, 1.05,
        "이상적인 상태!\nTrain과 Val 간격이 좁고\n모두 안정적으로 하락",
        ha="center", va="center", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#ECFDF5", edgecolor="#10B981"),
    )

    # (3) 과적합 (Overfitting)
    train_over = 0.08 + 1.55 * np.exp(-epochs / 5.5)
    val_over = 0.35 + 1.30 * np.exp(-epochs / 5.5) + 0.0042 * np.maximum(0, epochs - 10) ** 2
    best_ep = 11
    axes[2].plot(epochs, train_over, color="#2563EB", lw=2.3, label="Train Loss")
    axes[2].plot(epochs, val_over, color="#EF4444", lw=2.3, linestyle="--", label="Val Loss")
    axes[2].axvline(best_ep, color="#6B7280", linestyle=":", lw=1.6)
    axes[2].scatter([best_ep], [val_over[best_ep - 1]], color="#EF4444", s=70, zorder=5)
    axes[2].annotate(
        "Early Stopping\n최적 중단 시점!",
        xy=(best_ep, val_over[best_ep - 1]),
        xytext=(15.5, 0.38),
        fontsize=8.8,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#EF4444"),
        arrowprops=dict(arrowstyle="->", color="#EF4444", lw=1.4),
    )
    axes[2].set_title("③ 과적합 (Overfitting)\nTrain은 ↓, Val은 다시 ↑", fontsize=11, fontweight="bold", color="#B91C1C")
    axes[2].set_ylim(0, 2.0)
    axes[2].set_xlabel("Epoch")
    axes[2].legend(loc="upper left", frameon=True)
    axes[2].text(
        17.5, 1.25,
        "처방:\n• Data Augmentation\n• Dropout / Weight Decay\n• Transfer Learning",
        ha="center", va="center", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF2F2", edgecolor="#F87171"),
    )

    fig.suptitle(
        "12차시 핵심 복습: Loss 곡선으로 진단하는 모델 상태와 처방전",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_dir / "overfitting_diagnosis.png")
    plt.close(fig)


def draw_box(ax, x, y, w, h, title, subtitle, facecolor, edgecolor, title_color="#111827"):
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=10, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=8.8, color="#374151")


def create_cnn_shape_flow_plot(output_dir: Path) -> None:
    """3. 이미지 축 순서 비교 + CIFAR-10 CNN Shape 변화 흐름도"""
    fig, ax = plt.subplots(figsize=(13.5, 5.4), dpi=150)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    # 상단 제목
    ax.text(
        5.0, 4.72,
        "텐서 Shape 완전 정복: OpenCV/Matplotlib → PyTorch CNN → Linear 분류기",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#111827",
    )

    # 상단 비교 바: OpenCV vs PyTorch
    draw_box(
        ax, 0.3, 3.55, 4.1, 0.85,
        "OpenCV / Matplotlib / PIL 이미지",
        "(H, W, C) = (32, 32, 3)   |   채널(RGB)이 맨 뒤!",
        facecolor="#FEF3C7", edgecolor="#D97706", title_color="#92400E",
    )
    ax.annotate(
        "", xy=(5.45, 3.97), xytext=(4.5, 3.97),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", color="#4B5563", lw=2.2),
    )
    ax.text(4.97, 4.25, "ToTensor()\n+ DataLoader", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#374151")

    draw_box(
        ax, 5.55, 3.55, 4.15, 0.85,
        "PyTorch CNN 입력 텐서 (4D)",
        "(B, C, H, W) = (64, 3, 32, 32)   |   채널이 2번째!",
        facecolor="#DBEAFE", edgecolor="#2563EB", title_color="#1E40AF",
    )

    # 구분선
    ax.plot([0.2, 9.8], [3.22, 3.22], color="#E5E7EB", lw=1.5, linestyle="--")
    ax.text(
        5.0, 2.95,
        "예시: CIFAR-10 (Batch=64, RGB 3채널, 32×32) 이미지가 CNN을 통과할 때 Shape 변화",
        ha="center", va="center", fontsize=10.5, fontweight="bold", color="#374151",
    )

    # 하단 파이프라인 5단계 박스
    steps = [
        ("① 입력 텐서", "(64, 3, 32, 32)\n4D 이미지 배치", "#EFF6FF", "#3B82F6", "#1D4ED8"),
        ("② Conv+Pool 1", "(64, 16, 16, 16)\n채널 3→16, 크기 ÷2", "#ECFDF5", "#10B981", "#047857"),
        ("③ Conv+Pool 2", "(64, 32, 8, 8)\n채널 16→32, 크기 ÷2", "#ECFDF5", "#10B981", "#047857"),
        ("④ Flatten()", "(64, 2048)\n32 × 8 × 8 = 2048", "#FEF2F2", "#EF4444", "#B91C1C"),
        ("⑤ Linear 출력", "(64, 10)\n10개 클래스 Logits", "#F5F3FF", "#8B5CF6", "#5B21B6"),
    ]

    xs = [0.2, 2.15, 4.1, 6.05, 8.0]
    w, h, y = 1.72, 1.35, 1.25
    for idx, (title, sub, fc, ec, tc) in enumerate(steps):
        draw_box(ax, xs[idx], y, w, h, title, sub, fc, ec, tc)
        if idx < len(steps) - 1:
            ax.annotate(
                "",
                xy=(xs[idx + 1] - 0.03, y + h / 2),
                xytext=(xs[idx] + w + 0.03, y + h / 2),
                arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.35", color="#6B7280", lw=1.8),
            )

    # 하단 핵심 팁 박스
    tip_box = patches.FancyBboxPatch(
        (0.3, 0.22), 9.4, 0.72,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor="#F9FAFB", edgecolor="#9CA3AF", linewidth=1.2,
    )
    ax.add_patch(tip_box)
    ax.text(
        5.0, 0.58,
        "[TIP] 에러 예방 공식: Conv2d(padding=1, kernel_size=3, stride=1)은 크기 유지!  MaxPool2d(2)는 가로·세로를 딱 절반(÷2)!\n"
        "→ Linear의 입력 크기(in_features) = 마지막 채널 수 × 남은 높이 × 남은 너비 = 32 × 8 × 8 = 2048",
        ha="center", va="center", fontsize=9.3, color="#1F2937", fontweight="bold",
    )

    fig.tight_layout()
    fig.savefig(output_dir / "cnn_shape_flow.png")
    plt.close(fig)


def main() -> None:
    setup_korean_font()
    output_dir = Path(__file__).parent
    create_double_softmax_plot(output_dir)
    create_overfitting_plot(output_dir)
    create_cnn_shape_flow_plot(output_dir)
    print(f"✅ 3개의 시각화 PNG를 생성했습니다: {output_dir}")


if __name__ == "__main__":
    main()
