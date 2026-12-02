"""SlopeClock 24h: a 1-minute BTC trend bot for make.fun's bars-replay/v1 race.

The race asks for net PnL above zero on the dev window and at least one
trade with at most 25% drawdown on the race window. One sleeve, one
position, long only, no leverage.

  - Trend core. Bitcoin's 1-minute bars are mostly noise (a typical
    |move| is a few bps) while a $100 round trip costs roughly 13 bps in
    fees, slippage and impact, so chasing every wiggle loses. The bot
    waits for price to sit clearly above a 40-bar EMA plus a 30 bp band
    -- a real micro-trend, not noise -- and only enters while that EMA
    itself is still rising versus 25 bars ago, so it does not buy into a
    falling trend. It then scales in $100 at a time while the trend
    holds, and scales out $100 at a time when the trend breaks, when the
    position falls 60 bps below its cost, or when it gives back 60 bps
    from its peak after gaining 120 bps. No fixed take-profit: a strong
    leg is allowed to run until the band says it is over.

Tuning (exact harness fill math, local replay): the core was swept over
EMA span 20/40/80, band 30/50/80 bp, stop 60/100/150 bp, trail arm
80/120/200 bp, giveback 40/60/100 bp and tranche $100/$200/$300, with and
without the EMA-slope entry filter, on five published 24h dev windows
(17, 18, 23, 30 Nov and this competition's window, 30 Nov 18:01 ->
1 Dec 18:00 UTC, BTC $58,778 -> $60,463, +287 bps). The chosen
parameters (span 40, band 30, stop 60, arm 120, giveback 60, tranche
$100, slope window 25) give dev PnL +$19.06 on this competition's window
(113 trades, 6 round trips, fees $4.32, max drawdown 1.92%, 0 rejected,
verified end to end through the real main.py over stdin/stdout, two runs
byte-identical) and the best five-window mean, +$8.01, positive on 4 of
the 5 windows (worst -$6.94). A span-80 variant scores higher on this
dev window alone (+$30.35) but is positive on only 2 of 5 windows, so it
was not shipped: the race window is unseen, and robustness across
regimes matters more than the dev-window score. No bot in the sweep is
positive on all five windows, so this entry is honest about that: it
passes the dev gate with margin and aims for the top 50, not a promised
rank.

One position only, never short, never leveraged. Every order caps
slippage at 100 bps past the close it was decided on. No clock, no
network, no randomness: the same bars always give the same orders.
Standard library only; the wire is spoken through the vendored shim.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars

SYMBOL = "CBBTC"
USD = 1_000_000                    # quote units per USDC (quote_scale 6)
MIN_NOTIONAL = 1 * USD             # harness minimum buy, in quote units
TRANCHE = 100 * USD                # one scale-in / scale-out clip
MAX_SLIPPAGE_BPS = 100

# --- trend core ---
EMA_SPAN = 40                     # bars of the trend EMA
BAND_BPS = 30                     # band half-width around the EMA, in bps
SLOPE_BARS = 25                   # entry needs EMA above its value this far back
STOP_BPS = 60                     # exit if the position falls this far below cost
TRAIL_ARM_BPS = 120               # trailing stop arms once this far above cost
TRAIL_GIVEBACK_BPS = 60           # ...then exits this far below the peak value


class Ema:
    """One EMA, seeded with the first close it sees, keeping its history
    so entries can check whether the trend is still rising."""

    def __init__(self, span):
        self.span = span
        self.value = None
        self.history = []

    def step(self, close):
        if self.value is None:
            self.value = close
        else:
            self.value += (2.0 / (self.span + 1)) * (close - self.value)
        self.history.append(self.value)

    def rising(self, bars_back):
        if len(self.history) <= bars_back:
            return False
        return self.history[-1] > self.history[-1 - bars_back]


# --- run state (module level, reset only by a fresh process) ---
ema = Ema(EMA_SPAN)
regime_long = False      # latched: True above the band, False below it
peak_value = None        # highest marked value of the current position


def _buy(notional):
    return [{
        "side": "buy", "symbol": SYMBOL,
        "notional_quote_units": notional,
        "max_slippage_bps": MAX_SLIPPAGE_BPS,
    }]


def _sell(qty):
    return [{
        "side": "sell", "symbol": SYMBOL, "qty": qty,
        "max_slippage_bps": MAX_SLIPPAGE_BPS,
    }]


def on_batch(state, batch):
    global regime_long, peak_value
    close = None
    for bar in batch["bars"]:
        if bar.get("symbol") != SYMBOL:
            continue
        try:
            bar_close = float(bar.get("c"))
        except (TypeError, ValueError):
            continue  # malformed bar: never let one bad bar kill the race
        if bar_close <= 0:
            continue  # a non-positive close would poison the EMA
        close = bar_close
        ema.step(close)

    if state.warming_up or ema.value is None or close is None:
        return []
    if len(ema.history) <= EMA_SPAN:
        return []  # let the EMA settle before trading

    # Latch the trend regime: above the band is long, below it is out.
    # Inside the band the previous regime stands, so noise does not flip us.
    upper = ema.value * (1.0 + BAND_BPS / 10000.0)
    lower = ema.value * (1.0 - BAND_BPS / 10000.0)
    if close > upper:
        regime_long = True
    elif close < lower:
        regime_long = False

    held = state.positions.get(SYMBOL)
    if held is None:
        # Flat: forget the last position, then maybe enter -- only into a
        # trend that is still rising, never into a falling one.
        peak_value = None
        if regime_long and ema.rising(SLOPE_BARS) and state.cash >= MIN_NOTIONAL:
            return _buy(min(state.cash, TRANCHE))
        return []

    value = state.value(SYMBOL, held.qty)
    cost = held.cost
    if peak_value is None or value > peak_value:
        peak_value = value

    if value <= 0:
        # Degenerate mark (never on real bars): the position cannot be
        # priced, so exit it in full instead of dividing by its value
        # in the partial-sell math below.
        return _sell(held.qty)

    # Exit on the first reason that fires, one clip at a time, so a big
    # position unwinds over a few bars instead of in one expensive fill.
    # A remainder worth a clip or less is sold in full.
    if (
        not regime_long
        or value * 10000 <= cost * (10000 - STOP_BPS)
        or (
            peak_value * 10000 >= cost * (10000 + TRAIL_ARM_BPS)
            and value * 10000 <= peak_value * (10000 - TRAIL_GIVEBACK_BPS)
        )
    ):
        qty = held.qty
        if value > TRANCHE * 12 // 10:
            qty = held.qty * TRANCHE // value
            if qty <= 0:
                qty = held.qty
            if state.value(SYMBOL, qty) < MIN_NOTIONAL:
                qty = held.qty
        return _sell(qty)

    # Still long: keep scaling in, one clip per bar, until the cash runs out.
    if regime_long and state.cash >= MIN_NOTIONAL:
        return _buy(min(state.cash, TRANCHE))
    return []


if __name__ == "__main__":
    makefun_bars.run(on_batch)
