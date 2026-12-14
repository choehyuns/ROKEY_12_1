"""
12기 1조 4주차 스터디 미니 실습 (정답 코드) — 망가진 PyTorch CNN 분류기 구출하기!

5가지 단골 버그와 도전 과제(Transfer Learning)가 모두 수정된 정답 코드입니다.
각 수정 지점은 `# ✅ [수정]` 주석으로 표시되어 있습니다.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


def create_pattern_dataset(num_per_class: int = 120, seed: int = 42) -> tuple[TensorDataset, TensorDataset]:
    """3가지 패턴(0: 가로줄, 1: 세로줄, 2: 대각선)을 가진 (3, 16, 16) 미니 이미지 생성"""
    torch.manual_seed(seed)
    images, labels = [], []

    for cls in range(3):
        for _ in range(num_per_class):
            img = torch.randn(3, 16, 16) * 0.35
            if cls == 0:  # 가로줄 패턴
                img[:, [4, 8, 12], :] += 1.5
            elif cls == 1:  # 세로줄 패턴
                img[:, :, [4, 8, 12]] += 1.5
            else:  # 대각선 패턴
                idx = torch.arange(16)
                img[:, idx, idx] += 1.8
            images.append(img)
            labels.append(cls)

    x = torch.stack(images)  # (360, 3, 16, 16)
    y = torch.tensor(labels, dtype=torch.long)

    perm = torch.randperm(len(x))
    split = int(len(x) * 0.8)
    train_ds = TensorDataset(x[perm[:split]], y[perm[:split]])
    val_ds = TensorDataset(x[perm[split:]], y[perm[split:]])
    return train_ds, val_ds


class PatternCNN(nn.Module):
    """입력: (B, 3, 16, 16) -> 출력: 3개 클래스 Logits (B, 3)"""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # (B, 3, 16, 16) -> Conv(padding=1) -> (B, 16, 16, 16) -> MaxPool(2) -> (B, 16, 8, 8)
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # (B, 16, 8, 8) -> Conv(padding=1) -> (B, 32, 8, 8) -> MaxPool(2) -> (B, 32, 4, 4)
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=0.5)

        # ✅ [수정 1] MaxPool2d(2) 2회 통과 후 크기는 16 -> 8 -> 4이므로 32 * 4 * 4 = 512!
        self.fc = nn.Linear(32 * 4 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.fc(x)

        # ✅ [수정 2] CrossEntropyLoss가 내부적으로 Softmax를 계산하므로 원시 점수(Logits) 그대로 반환!
        return x


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        # ✅ [수정 3] 매 배치마다 이전 기울기 초기화! (안 하면 기울기가 계속 누적됨)
        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    # ✅ [수정 4] 평가 모드 전환(Dropout 비활성화) + 기울기 계산 끄기(속도/메모리 절약)
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)  # shape: (batch_size, 3)

            # ✅ [수정 5] 각 샘플(dim=0)마다 클래스 축(dim=1)에서 최댓값 인덱스 추출!
            preds = outputs.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total


# ==============================================================================
# [도전 과제 — Step 3 정답] Transfer Learning: Backbone 동결 + FC 교체
# ==============================================================================
class MiniPretrainedNet(nn.Module):
    """사전학습된 모델(ResNet 등)의 구조(backbone + fc)를 단순화한 예시 모델"""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.fc = nn.Linear(16, 1000)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.backbone(x))


def build_transfer_model(num_classes: int = 2) -> nn.Module:
    model = MiniPretrainedNet()

    # ✅ [수정 A] 사전학습된 특징 추출부(backbone)의 가중치 고정(Freeze)
    for param in model.backbone.parameters():
        param.requires_grad = False

    # ✅ [수정 B] 마지막 분류기(fc)만 내 클래스 수(num_classes)에 맞게 새로 교체 (기본 requires_grad=True)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"사용 장치: {device}")

    train_ds, val_ds = create_pattern_dataset()
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    model = PatternCNN(num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)

    print("\n=== 학습 시작 (15 Epochs) ===")
    final_loss = 0.0
    for epoch in range(1, 16):
        final_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        if epoch in (1, 5, 10, 15):
            val_acc = evaluate(model, val_loader, device)
            print(f"Epoch {epoch:2d} | Train Loss: {final_loss:.4f} | Val Acc: {val_acc * 100:5.1f}%")

    # 자가 진단 체크!
    acc_run1 = evaluate(model, val_loader, device)
    acc_run2 = evaluate(model, val_loader, device)
    print("\n=== 자동 버그 진단 결과 ===")
    print(f"1) 최종 Loss < 0.25 여부       : {'✅ 통과!' if final_loss < 0.25 else '❌ 실패'} (Loss={final_loss:.4f})")
    print(f"2) 평가 2회 결과 일관성 여부   : {'✅ 통과!' if acc_run1 == acc_run2 else '❌ 실패'} ({acc_run1*100:.1f}% vs {acc_run2*100:.1f}%)")
    print(f"3) 최종 검증 정확도 >= 90% 여부: {'✅ 통과!' if acc_run1 >= 0.90 else '❌ 실패'} ({acc_run1*100:.1f}%)")

    # 도전 과제 검증
    tl_model = build_transfer_model(num_classes=2)
    frozen_ok = all(not p.requires_grad for p in tl_model.backbone.parameters())
    fc_ok = tl_model.fc.out_features == 2 and all(p.requires_grad for p in tl_model.fc.parameters())
    print(f"4) [도전] Transfer Learning    : {'✅ 통과!' if (frozen_ok and fc_ok) else '❌ 확인 필요'}")


if __name__ == "__main__":
    main()
