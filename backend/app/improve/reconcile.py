"""Score logged live forecasts against actual closing prices.

    python -m app.improve.reconcile
"""

import json

from .ledger import Ledger


def main():
    led = Ledger()
    print(json.dumps(led.reconcile(), indent=1))
    print(json.dumps(led.summary(), indent=1, default=str))


if __name__ == "__main__":
    main()
