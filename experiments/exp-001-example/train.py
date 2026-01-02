"""Example training script with MLflow tracking."""

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from common import ExperimentTracker, set_seed


def main():
    # Set seed for reproducibility
    set_seed(42)

    # Initialize experiment tracker
    tracker = ExperimentTracker("exp-001-example")

    # Load data
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Hyperparameters
    params = {
        "n_estimators": 100,
        "max_depth": 5,
        "random_state": 42,
    }

    with tracker.run(run_name="baseline"):
        # Log parameters
        tracker.log_params(params)

        # Train model
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)

        # Evaluate
        train_acc = model.score(X_train, y_train)
        test_acc = model.score(X_test, y_test)

        # Log metrics
        tracker.log_metrics({
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
        })

        print(f"Train accuracy: {train_acc:.4f}")
        print(f"Test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
