class ConstRng:
    """Atrapa generatora: każdy rzut daje tę samą wartość (np. 20 = trafienie krytyczne, 1 = pudło)."""

    def __init__(self, value):
        self.value = value

    def randint(self, a, b):
        return self.value

    def choice(self, seq):
        return seq[0]
