from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)       # 1,797 images
A, B, a, b = train_test_split(X, y, test_size=0.25,
                              stratify=y, random_state=0)
model = make_pipeline(StandardScaler(),
                      LogisticRegression(max_iter=2000))
grid = {"logisticregression__C": [0.01, 0.1, 1, 10]}
search = GridSearchCV(model, grid, cv=5)
search.fit(A, a)                          # scaling is inside
print("best:", search.best_params_)
print("error in cross-validation: %.3f" % (1 - search.best_score_))
print("error on the test set    : %.3f" % (1 - search.score(B, b)))
