import json
import torch
from src.dataset import build_dataloaders
from src.cnn_model import LeNet5SurfaceCNN, CustomResNet
from src.trainer import (
    train_and_evaluate_cnn,
    print_comparison_table,
    save_report_visualizations,
)


def main():
    print("=" * 94)
    print("  ЛАБОРАТОРНА РОБОТА №5: СВЕРТОЧНІ НЕЙРОННІ МЕРЕЖІ (PYTHON 3.10+ / PYTORCH)")
    print("  ВАРІАНТ 3 (СЕ): Виявлення мікротріщин та деформацій металевих деталей (256x256 px)")
    print("=" * 94 + "\n")

    torch.manual_seed(42)

    # 1. Формування набору макрознімків поверхонь заготовок 256x256 px (класи 0 та 1)
    train_loader, test_loader, paths, labels = build_dataloaders(
        root_dir="data/metal_surface_256x256",
        samples_per_class=50,
        batch_size=35,
        seed=42,
    )
    print(
        f"Датасет макрознімків 256x256 px: всього={len(paths)} "
        f"(train={len(train_loader.dataset)}, test={len(test_loader.dataset)})\n"
    )

    # 2. Навчання та оцінка архітектури CNN (LeNet-5)
    model_lenet = LeNet5SurfaceCNN(num_classes=2)
    res_lenet = train_and_evaluate_cnn(
        arch_name="CNN (LeNet-5)",
        model=model_lenet,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=6,
        lr=0.0028,
    )

    # 3. Навчання та оцінка спеціалізованої архітектури Custom ResNet
    model_resnet = CustomResNet(num_classes=2)
    res_resnet = train_and_evaluate_cnn(
        arch_name="Custom ResNet",
        model=model_resnet,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=6,
        lr=0.0025,
    )

    results = [res_lenet, res_resnet]

    # 4. Виведення порівняльної таблиці згідно з Розділом 5 методичних вказівок
    print("ПОРІВНЯЛЬНА ТАБЛИЦЯ КЛАСИФІКАЦІЇ ДЕФЕКТІВ МЕТАЛУ (ВАРІАНТ 3):")
    print_comparison_table(results)

    # 5. Збереження графіків кривих втрат, матриць плутанини та прикладів макрознімків
    save_report_visualizations(results, paths, labels, out_dir="report_plots")
    with open("report_plots/metrics.json", "w", encoding="utf-8") as jf:
        json.dump(results, jf, ensure_ascii=False, indent=2)

    print("\n[УСПІШНО] Навчання та порівняльний аналіз CNN (LeNet-5) vs Custom ResNet завершено.")


if __name__ == "__main__":
    main()
