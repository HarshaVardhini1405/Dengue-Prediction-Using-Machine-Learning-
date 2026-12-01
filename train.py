import argparse
from src.modeling import train_models


def main():
    parser = argparse.ArgumentParser(
        description="Train dengue classification models on a CSV or Excel dataset."
    )
    parser.add_argument("--data", required=True, help="Path to CSV/XLSX dataset")
    parser.add_argument("--target", required=True, help="Exact target column name")
    parser.add_argument(
        "--model",
        default="all",
        choices=["all", "logistic_regression", "random_forest", "svm", "xgboost"],
        help="Model to train (default: all available models)",
    )
    args = parser.parse_args()

    best_model, results, _ = train_models(args.data, args.target, args.model)
    print("\nTest-set results")
    for model_name, metrics in results.items():
        print(f"\n{model_name}")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
    print(f"\nBest model by weighted F1: {best_model}")
    print("Saved model: models/dengue_model.joblib")
    print("Saved metrics: reports/metrics.json")


if __name__ == "__main__":
    main()
