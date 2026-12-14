"""
12기 1조 4주차 스터디 미니 실습 — 망가진 PyTorch CNN 분류기 구출하기! (버그 5개 찾기)

실행 환경:
- Google Colab 또는 PyTorch가 설치된 파이썬 환경 (CPU에서 3~5초 만에 완료!)
- 별도 데이터 다운로드 없이, 3가지 패턴(가로줄 / 세로줄 / 십자) 미니 이미지를 자동 생성합니다.

미션 안내:
아래 코드에는 AI 입문자가 가장 자주 저지르는 단골 버그 5개가 숨어 있습니다.
`# 🐛 [버그 N]` 주석을 따라가며 하나씩 고쳐 보세요!

- Step 1 (함께 풀기): 버그 1 (Shape 불일치) & 버그 5 (argmax 축 오류) → 먼저 에러 없이 돌아가게 만들기!
- Step 2 (함께 풀기): 버그 2 (이중 Softmax) & 버그 3 (zero_grad 누락) & 버그 4 (eval/no_grad 누락) → 학습을 정상화하기!
- Step 3 (도전 과제): 맨 아래 `build_transfer_model()` 함수의 Transfer Learning 버그 2개 고치기!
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

    # 무작위 섞기 후 80% Train / 20% Val 분할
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

        # 🐛 [버그 1] MaxPool2d(2)를 2번 거쳤는데 Linear 입력 크기가 맞을까요?
        # 힌트: 16 -> 8 -> 4! 마지막 채널(32) × 높이 × 너비를 계산해 보세요.
        self.fc = nn.Linear(32 * 8 * 8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.fc(x)

        # 🐛 [버그 2] CrossEntropyLoss를 쓸 건데 여기서 softmax를 또 적용해도 될까요?
        # 힌트: CrossEntropyLoss 내부에 이미 LogSoftmax가 포함되어 있습니다!
        return torch.softmax(x, dim=1)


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

        # 🐛 [버그 3] 이전 배치의 기울기(grad)를 초기화하는 필수 한 줄이 빠졌습니다!
        # 힌트: optimizer.______()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    # 🐛 [버그 4] 평가 모드 전환(Dropout 끄기)과 기울기 계산 끄기가 빠졌습니다!
    # 힌트: model.____() 와 with torch.________(): 를 추가해 보세요.
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)  # shape: (batch_size, 3)

        # 🐛 [버그 5] 각 샘플(행)에서 가장 점수가 높은 클래스(열)를 골라야 하는데 축(dim)이 틀렸습니다!
        # 힌트: (batch_size, num_classes)에서 클래스 축은 dim=0일까요, dim=1일까요?
        preds = outputs.argmax(dim=0)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return correct / total


# ==============================================================================
# [도전 과제 — Step 3] 14~15차시 Transfer Learning 버그 2개 고치기 (선택)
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
        self.fc = nn.Linear(16, 1000)  # ImageNet 1000개 클래스 가정

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.backbone(x))


def build_transfer_model(num_classes: int = 2) -> nn.Module:
    """
    사전학습된 모델(MiniPretrainedNet)을 가져와:
    1) 특징 추출부(backbone)의 가중치는 얼리고(Freeze)
    2) 마지막 분류기(fc)만 내 클래스 수(num_classes)에 맞게 교체하여 학습 가능하게 만드세요.
    """
    model = MiniPretrainedNet()

    # TODO (도전 버그 A): backbone 가중치를 얼려야 하는데 반대로 True가 되어 있습니다!
    for param in model.backbone.parameters():
        param.requires_grad = True

    # TODO (도전 버그 B): model.fc를 num_classes(2개) 출력으로 교체하세요!
    # (현재는 1000개 출력 그대로 남아 있습니다)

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
    print(f"1) 최종 Loss < 0.25 여부       : {'✅ 통과!' if final_loss < 0.25 else '❌ 아직 높음 (버그 2, 3 확인!)'} (Loss={final_loss:.4f})")
    print(f"2) 평가 2회 결과 일관성 여부   : {'✅ 통과!' if acc_run1 == acc_run2 else '❌ 결과가 매번 바뀜 (버그 4 model.eval() 확인!)'} ({acc_run1*100:.1f}% vs {acc_run2*100:.1f}%)")
    print(f"3) 최종 검증 정확도 >= 90% 여부: {'✅ 통과!' if acc_run1 >= 0.90 else '❌ 정확도 부족 (버그 1~5 다시 점검!)'} ({acc_run1*100:.1f}%)")


if __name__ == "__main__":
    main()
