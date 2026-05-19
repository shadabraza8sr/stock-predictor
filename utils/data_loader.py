import yfinance as yf

def load_data(ticker):

    data = yf.download(
        ticker,
        start="2020-01-01"
    )

    return data