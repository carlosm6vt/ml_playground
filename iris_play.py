from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def main():
    # 1) load data
    X, y = load_iris(return_X_y=True)

    # 2) split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3) model
    clf = LogisticRegression(max_iter=200)

    # 4) train
    clf.fit(X_train, y_train)

    # 5) evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {acc:.3f}")

if __name__ == "__main__":
    main()

