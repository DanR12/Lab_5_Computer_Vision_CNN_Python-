import torch
import torch.nn as nn


class LeNet5SurfaceCNN(nn.Module):
    """
    Класична сверточна нейронна мережа CNN (LeNet-5), адаптована для бінарної
    класифікації макрознімків металевих поверхонь 256x256 px (Варіант 3).
    """

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5, stride=2, padding=2),   # 256 -> 128
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=4, stride=4),                 # 128 -> 32
            nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),  # 32 -> 28
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),                 # 28 -> 14
            nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=0), # 14 -> 10
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((5, 5)),                          # 32 x 5 x 5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 5 * 5, 120),
            nn.ReLU(inplace=True),
            nn.Linear(120, 84),
            nn.ReLU(inplace=True),
            nn.Linear(84, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ResidualBlock(nn.Module):
    """Базовий залишковий блок (Residual Block) із прямим пропуском (Skip Connection)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels, momentum=0.35)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels, momentum=0.35)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels, momentum=0.35),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return self.relu(out)


class CustomResNet(nn.Module):
    """
    Спеціалізована залишкова сверточна мережа Custom ResNet для виявлення
    мікротріщин та поверхневих деформацій на макрознімках 256x256 px (Варіант 3).
    Поєднує Global Average Pooling та Global Max Pooling для фіксації
    локальних тонких дефектів на тлі шліфованого металу.
    """

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),  # 256 -> 128
            nn.BatchNorm2d(16, momentum=0.35),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResidualBlock(16, 32, stride=2)  # 128 -> 64
        self.layer2 = ResidualBlock(32, 64, stride=2)  # 64 -> 32
        self.layer3 = ResidualBlock(64, 128, stride=2) # 32 -> 16
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        feat = torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1)
        return self.head(feat)
