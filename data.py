import yfinance as yf
import pandas as pd
import torch


def get_data(ticker):
    df = yf.download(tickers=ticker , start="2016-1-1")
    data = pd.DataFrame()
    df_without_volume = df.drop(columns = ["Volume"])

    
    SMA_10 = df_without_volume.rolling(10).mean()
    SMA_50 = df_without_volume.rolling(50).mean()
    SMAR = SMA_10 / SMA_50
    data = pd.concat([data , SMAR.add_suffix("_SMAR")] , axis=1)   #Simply Moving Average Ratio

    Middle_BB = df_without_volume.rolling(20).mean()
    Upper_BB = Middle_BB + 2*df_without_volume.rolling(20).std()
    Lower_BB = Middle_BB - 2*df_without_volume.rolling(20).std()
    BBB = (Upper_BB - Lower_BB)/Middle_BB
    data = pd.concat([data , BBB.add_suffix("_BBB")] , axis=1)  #Bollinger Band Bandwidth

    price_change = df_without_volume - df_without_volume.shift(1)
    average_gain = ((price_change>0)*price_change).rolling(14).mean()
    average_loss = -((price_change<0)*price_change).rolling(14).mean()
    RS = (average_gain/average_loss)  # Relative Strength
    RSI = (RS/(1+RS)) #*100
    data = pd.concat([data , RSI.add_suffix("_RSI")] , axis=1)   #Relative Strength Index

    VMA = df["Volume"].rolling(15).mean()
    VMAR = df["Volume"]/VMA
    data = pd.concat([data , VMAR.add_suffix("_VMAR")] , axis=1) #Volume Moving Average Ratio

    Return = (df["Close"].shift(-1) - df["Close"])/df["Close"]
    data = pd.concat([data , Return.add_suffix("_Return")] , axis=1).dropna()


    data_X = data[49:-1].iloc[: , :-1]
    data_y = data[49:-1].iloc[: , -1]

    return data_X , data_y


def split(training_percent , device , data_X , data_y):
    X = torch.tensor(data_X.to_numpy())
    y = torch.tensor(data_y.to_numpy())

    training_period = int(training_percent*(len(X)))

    X_train = X[:training_period]
    y_train = y[:training_period].unsqueeze(1)
    X_test = X[training_period:]
    y_test = y[training_period:].unsqueeze(1)
    return X_train , y_train , X_test , y_test



if __name__=="__main__":
    x,y = get_data("AAPL")
    print(x)