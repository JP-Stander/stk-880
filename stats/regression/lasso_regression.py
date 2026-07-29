from sklearn.linear_model import Lasso

def lasso_regression(X_train, y_train, X_test, alpha=1.0):
    
    model = Lasso(alpha=alpha)
    
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    
    return predictions
