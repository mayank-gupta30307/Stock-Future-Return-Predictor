import matplotlib.pyplot as plt
import xgboost as xgb
import numpy as np
import matplotlib.pyplot as plt

class XGBoost_Model():
    def __init__(self , parameters , feature_names , epochs , X_train , y_train , X_test , y_test):
        super().__init__()
        self.X_train = X_train.numpy()
        self.y_train = y_train.numpy()
        self.X_test = X_test.numpy()
        self.y_test = y_test.numpy()

        self.feature_names = feature_names
        self.parameters = parameters
        self.dtrain = xgb.DMatrix(X_train , label = y_train , feature_names = feature_names)
        self.dtest  = xgb.DMatrix(X_test , label = y_test , feature_names = feature_names)
        self.eval_list = [(self.dtest, 'eval'), (self.dtrain, 'train')]
        self.Model = xgb.train(self.parameters, self.dtrain, num_boost_round = epochs, evals=self.eval_list, early_stopping_rounds = 10)
    

    def plot_importance(self):
        plt.figure()
        xgb.plot_importance(self.Model)
        plt.show()


    def pnl_graph(self , threshold):
        preds = self.Model.predict(self.dtest)

        actual_returns = self.y_test.squeeze()
        signals = np.where(preds > threshold,1,np.where(preds < -threshold, -1, 0))
        shifted_signals = np.roll(signals, 1)
        shifted_signals[0] = 0 
        strategy_returns = shifted_signals * actual_returns
        actual_returns = actual_returns
        model_return = np.cumprod(1 + strategy_returns)
        actual_returns = np.cumprod(1 + actual_returns)

        plt.figure(figsize=(12,6))
        plt.plot(model_return, label="XGBoost Model Return", linewidth=2)
        plt.plot(actual_returns, label="Buy & Hold Return", linewidth=2)
        plt.xlabel("Trading Days")
        plt.ylabel("Portfolio Value")
        plt.title("Model vs Buy & Hold")
        plt.grid(True)
        plt.legend()
        plt.show()

        print(f"Model Return : {(model_return[-1]-1)*100:.2f}%")
        print(f"Buy & Hold Return      : {(actual_returns[-1]-1)*100:.2f}%")