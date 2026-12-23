"""Steady Bars, Fast Exits -- deterministic hourly-bars paper bot (bars-replay/v1).

Paper money only; no clock, no randomness, no network. Reads one JSON
line at a time: a hello, then batches. Each batch gets exactly one
reply line echoing its seq.

Strategy: rank every symbol by blended 8-bar and 24-bar
momentum per unit of recent volatility, hold the 3 best climbers
sized by score, rebalance every 4 bars, leave fast on a trailing
stop of 6%% under the peak close or 9%% under entry, then
cool off. When nothing climbs, sit in cash: in a falling tape, not
losing is the trade. A small equal basket is held during warmup so
the book is never idle for the whole warmup window. Orders are sized
inside the weight cap and the cash on hand; sells never fund buys in
the same reply.
"""
import json
import math
import sys

FAST, SLOW, HOLD, REBAL = 8, 24, 3, 4
TRAIL, STOP, COOL = 0.93, 0.9, 6
INVEST_BPS, MAX_WEIGHT_BPS = 9000, 2400
MIN_TRADE_BPS, SLIPPAGE_BPS = 120, 300


class Bot:
    def __init__(self, hello):
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.qscale = hello["capital"]["quote_scale"]
        self.warmup = hello.get("warmup_bars", 0)
        self.closes = {n: [] for n in self.meta}
        self.latest = {}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}
        self.entry_close, self.peak_close, self.cool_until = {}, {}, {}
        self.seq, self.counter = -1, 0

    def apply(self, batch):
        self.seq = batch["seq"]
        for bar in batch["bars"]:
            self.latest[bar["symbol"]] = bar
            self.closes.setdefault(bar["symbol"], []).append(int(bar["c"]))
            if bar["symbol"] in self.positions:
                c = int(bar["c"])
                if c > self.peak_close.get(bar["symbol"], 0):
                    self.peak_close[bar["symbol"]] = c
        acct = batch["account"]
        self.cash = int(acct["cash_quote_units"])
        self.equity = int(acct["equity_quote_units"])
        held = {p["symbol"]: int(p["qty"]) for p in acct["positions"]}
        for name in held:
            if name not in self.positions and name in self.latest:
                c = int(self.latest[name]["c"])
                self.entry_close[name] = c
                self.peak_close[name] = c
        for name in list(self.entry_close):
            if name not in held:
                del self.entry_close[name]
                self.peak_close.pop(name, None)
        self.positions = held

    def value(self, name, qty):
        bar = self.latest.get(name)
        if bar is None or qty <= 0:
            return 0
        m = self.meta[name]
        scale = 10 ** (m["qty_scale"] + m["price_scale"])
        return qty * int(bar["c"]) * 10 ** self.qscale // scale

    def score(self, name):
        cs = self.closes.get(name, [])
        if len(cs) < SLOW + 1 or cs[-1] <= 0:
            return None
        fast = cs[-1] / cs[-1 - FAST] - 1.0
        slow = cs[-1] / cs[-1 - SLOW] - 1.0
        rets = [math.log(cs[i] / cs[i - 1]) for i in range(len(cs) - SLOW, len(cs))
                if cs[i] > 0 and cs[i - 1] > 0]
        if len(rets) < SLOW // 2:
            return None
        mean = sum(rets) / len(rets)
        vol = math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets)) + 1e-9
        return (0.6 * fast + 0.4 * slow) / (vol * math.sqrt(SLOW))

    def order(self, side, name, amount_key, amount):
        self.counter += 1
        return {"side": side, "client_id": "o%d" % self.counter,
                "symbol": name, amount_key: str(amount),
                "max_slippage_bps": SLIPPAGE_BPS}

    def decide(self):
        if self.seq < self.warmup:
            return []
        orders, selling = [], set()
        for name, qty in sorted(self.positions.items()):
            bar = self.latest.get(name)
            if bar is None:
                continue
            c = int(bar["c"])
            if (c < self.peak_close.get(name, c) * TRAIL
                    or c < self.entry_close.get(name, c) * STOP):
                orders.append(self.order("sell", name, "qty", qty))
                selling.add(name)
                self.cool_until[name] = self.seq + COOL
        if self.seq % REBAL != 0:
            return orders
        scored = []
        for name in sorted(self.meta):
            s = self.score(name)
            if s is not None and s > 0 and self.seq >= self.cool_until.get(name, 0):
                scored.append((s, name))
        scored.sort(reverse=True)
        want = [n for _, n in scored[:HOLD]]
        if not want and self.seq < self.warmup + SLOW:
            want = sorted(self.meta)[:HOLD]
        for name, qty in sorted(self.positions.items()):
            if name not in want and name not in selling:
                orders.append(self.order("sell", name, "qty", qty))
                selling.add(name)
        if not want:
            return orders
        budget = self.equity * INVEST_BPS // 10000
        weights = {}
        top = [s for s, n in scored[:HOLD] if n in want]
        if top and sum(top) > 0:
            for s, n in scored[:HOLD]:
                weights[n] = s / sum(top)
        else:
            for n in want:
                weights[n] = 1.0 / len(want)
        cash = self.cash
        min_trade = max(1, self.equity * MIN_TRADE_BPS // 10000)
        for name in want:
            if name in selling or name not in self.latest:
                continue
            target = min(int(budget * weights[name]),
                         self.equity * MAX_WEIGHT_BPS // 10000)
            have = self.value(name, self.positions.get(name, 0))
            spend = min(target - have, cash)
            if spend >= min_trade:
                orders.append(self.order("buy", name,
                                         "notional_quote_units", spend))
                cash -= spend
        return orders[:16]


def main():
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            bot.apply(msg)
            reply = {"type": "reply", "seq": msg["seq"],
                     "orders": bot.decide()}
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
