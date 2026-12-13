from sklearn.svm import SVC


def fit_linear_svm(x, y, c):
    return SVC(kernel="linear", C=c).fit(x, y)
