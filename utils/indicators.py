def add_indicators(data):

    data['MA50'] = data['Close'].rolling(50).mean()

    data['MA100'] = data['Close'].rolling(100).mean()

    return data