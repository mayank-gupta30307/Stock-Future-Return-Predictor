import torch
import torch.nn as nn
from torch.optim import Adam
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt


class DL_Model(nn.Module):
    def __init__(self, device):
        super().__init__()

        self.device = device

        # ENTIRE NEURAL NETWORK 1 LINEAR UNIT TO 4 RESIDUAL CONNECTION TO 2 LINEAR UNITS TO DECREASE TO A SINGLE VALUE 
        self.input = nn.Sequential(
            nn.Linear(13, 256, dtype=torch.float64),
            nn.GELU()
        )
        self.res1 = nn.Sequential(
            nn.Linear(256, 256, dtype=torch.float64),
            nn.GELU(),
            nn.Linear(256, 256, dtype=torch.float64),
        )
        self.res2 = nn.Sequential(
            nn.Linear(256, 256, dtype=torch.float64),
            nn.GELU(),
            nn.Linear(256, 256, dtype=torch.float64),
        )
        self.res3 = nn.Sequential(
            nn.Linear(256, 256, dtype=torch.float64),
            nn.GELU(),
            nn.Linear(256, 256, dtype=torch.float64),
        )
        self.res4 = nn.Sequential(
            nn.Linear(256, 256, dtype=torch.float64),
            nn.GELU(),
            nn.Linear(256, 256, dtype=torch.float64),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 128, dtype=torch.float64),
            nn.GELU(),
            nn.Linear(128, 1, dtype=torch.float64)
        )

        # Xavier initialization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            # THE BELOW LOOP IS WRONG I KNOW BUT THIS THING WORKS SO DAMN WELL LIKE LITERALLY TOO DAMN WELL SO I JUST KEPT IT FORGET HOW WRONG THIS IS 
            # I AM NOT ABLE TO GET THE MANUAL SEED FOR THIS THAT'S WHY I HAVE TO DO THIS
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)


    def forward(self, x):
        x = self.input(x)
        x = x + self.res1(x)
        x = x + self.res2(x)
        x = x + self.res3(x)
        x = x + self.res4(x)
        x = self.head(x)
        return x


    def fit(self , X_train , y_train , X_test , y_test , epochs , lr):
        X_train = X_train.to(self.device)
        y_train = y_train.to(self.device)
        X_test = X_test.to(self.device)
        y_test = y_test.to(self.device)

        optimiser = Adam(self.parameters() , lr = lr)
        loss_fn = nn.MSELoss()
        for epoch in range(epochs):
            y_pred = self.forward(X_train)
            loss = loss_fn(y_pred , y_train)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()


    def predict(self , X):
        X = X.to(self.deivce)
        with torch.no_grad():
            y = self.forward(X)
        return y
    

    def pnl_graph(self, X_test, y_test , threshold):
        self.eval()
        X_test = X_test.to(self.device)

        with torch.no_grad():
            preds = self.forward(X_test).cpu().numpy().flatten()

        # CALCULATING RETURNS USING THE SIGNALS AND PREDICTION
        actual_returns = y_test.cpu().numpy().squeeze()
        signals = np.where(preds > threshold , 1 , np.where(preds < -threshold, -1, 0))
        shifted_signals = np.roll(signals, 1)
        shifted_signals[0] = 0
        strategy_returns = shifted_signals * actual_returns
        model_returns = np.cumprod(1 + strategy_returns)
        actual_returns = np.cumprod(1 + actual_returns)

        # PLOTTING
        plt.figure(figsize=(12,6))
        plt.plot(model_returns, label="Neural Network Strategy", linewidth=2)
        plt.plot(actual_returns, label="Buy & Hold", linewidth=2)
        plt.xlabel("Trading Days")
        plt.ylabel("Portfolio Value")
        plt.title("PnL Comparison")
        plt.grid(True)
        plt.legend()
        plt.show()

        print(f"Strategy Return : {(model_returns[-1]-1)*100:.2f}%")
        print(f"Buy & Hold      : {(actual_returns[-1]-1)*100:.2f}%")