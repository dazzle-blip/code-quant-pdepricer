class Underlying:
    def __init__(self, spot, ticker=None, assetclass=None, ccy=None):
        self.spot = spot
        self._ticker = ticker
        self._assetclass = assetclass
        self._ccy = ccy

    def times(self):
        return None
