"""Market data access.

>>> THIS IS THE PLACEHOLDER. No market data provider is wired in yet. <<<

Everything downstream (calibrate.py, dataset.py) talks to a `MarketDataSource`. To connect a
provider, subclass it and implement the methods below, then register it in `get_source`.
Until then the default source raises `MarketDataNotConfigured` with these instructions, and
`CsvFolderSource` lets you work from files you downloaded yourself.

Option chain format (one row per contract, one DataFrame per quote date):

    quote_date    date of the quote
    expiry        expiry date
    strike        strike price
    option_type   "C" or "P"
    bid, ask      end-of-day quotes
    forward       optional: forward price of the index for this expiry
    discount      optional: discount factor to this expiry

If `forward` and `discount` are absent they are inferred from put-call parity.

Index closes format: columns date, spx, vix (VIX in index points, e.g. 17.3).
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from datetime import date
from pathlib import Path

import pandas as pd

CHAIN_COLUMNS = ("quote_date", "expiry", "strike", "option_type", "bid", "ask")


class MarketDataNotConfigured(RuntimeError):
    pass


class MarketDataSource(ABC):
    @abstractmethod
    def trading_days(self, end: date, n: int) -> list[date]:
        """The last `n` trading days up to and including `end`, oldest first."""

    @abstractmethod
    def option_chain(self, day: date) -> pd.DataFrame:
        """End-of-day S&P 500 index option chain for `day` (format in the module docstring)."""

    @abstractmethod
    def index_closes(self, start: date, end: date) -> pd.DataFrame:
        """Daily closes of the S&P 500 and the VIX: columns date, spx, vix."""


class PlaceholderSource(MarketDataSource):
    """Default source. Raises until a real provider is connected."""

    _message = ("No market data source is configured. Either (1) implement a MarketDataSource for your "
                "provider in hsp/market.py and register it in get_source, or (2) put files in a folder and "
                "use CsvFolderSource (set HSP_MARKET_SOURCE=csv and HSP_MARKET_DIR=<folder>). "
                "See the docstring of hsp/market.py for the expected formats.")

    def trading_days(self, end, n):
        raise MarketDataNotConfigured(self._message)

    def option_chain(self, day):
        raise MarketDataNotConfigured(self._message)

    def index_closes(self, start, end):
        raise MarketDataNotConfigured(self._message)


class OneTickSource(PlaceholderSource):
    """Stub for OneTick Cloud. NOT IMPLEMENTED: the queries below still have to be written.

    Intended queries (to be confirmed against your entitlements):
      option_chain   end-of-day records of all SPX / SPXW contracts for one day, with closing
                     bid and ask, strike, expiry and call/put flag
      index_closes   daily closes of the S&P 500 and VIX indices
    Credentials must come from the environment or a file outside the repository, never from code.
    """


class CsvFolderSource(MarketDataSource):
    """Files on disk:

        <folder>/options/YYYY-MM-DD.csv   one option chain per quote date (.parquet also accepted)
        <folder>/index.csv                columns date, spx, vix
    """

    def __init__(self, folder):
        self.folder = Path(folder)

    def _chain_files(self):
        files = {}
        for f in sorted((self.folder / "options").glob("*")):
            if f.suffix in (".csv", ".parquet"):
                try:
                    files[date.fromisoformat(f.stem)] = f
                except ValueError:
                    continue
        return files

    def trading_days(self, end, n):
        days = [d for d in self._chain_files() if d <= end]
        if not days and (self.folder / "index.csv").exists():
            days = [d for d in self.index_closes(date.min, end)["date"]]
        return sorted(days)[-n:]

    def option_chain(self, day):
        f = self._chain_files().get(day)
        if f is None:
            raise FileNotFoundError(f"no option chain file for {day} in {self.folder / 'options'}")
        df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
        missing = [c for c in CHAIN_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"{f.name} lacks columns {missing}")
        return df

    def index_closes(self, start, end):
        df = pd.read_csv(self.folder / "index.csv")
        df["date"] = pd.to_datetime(df["date"]).dt.date
        return df[(df["date"] >= start) & (df["date"] <= end)].sort_values("date").reset_index(drop=True)


def get_source(name: str | None = None, folder=None) -> MarketDataSource:
    """Source by name, or from HSP_MARKET_SOURCE (default: the placeholder)."""
    name = (name or os.environ.get("HSP_MARKET_SOURCE", "placeholder")).lower()
    if name == "csv":
        return CsvFolderSource(folder or os.environ.get("HSP_MARKET_DIR", "data/market"))
    if name == "onetick":
        return OneTickSource()
    if name == "placeholder":
        return PlaceholderSource()
    raise ValueError(f"unknown market data source '{name}'")
