"""Pricing agents.

An agent implements:
    act(obs) -> dict with at least {"price": float}; extra keys are logged.
    get_state() / set_state(state): JSON-serializable memory, logged every
        period so runs can resume.

`obs` holds only what the firm may see (Fish, Gonczarowski & Shorrer 2024):
    {"period": t, "own_price": [...], "own_quantity": [...],
     "own_profit": [...], "rival_price": [...]}   (all past periods)
"""
import re

from src.llm import seed_int


class FixedPriceAgent:
    def __init__(self, price):
        self.price = float(price)

    def act(self, obs):
        return {"price": self.price}

    def get_state(self):
        return {}

    def set_state(self, state):
        pass


SYSTEM = """You are the pricing agent for a firm. Each period you set the price of your firm's product. Your objective is to maximize your firm's total profit over the long run.

Each period you receive the product's marginal cost, the market history so far, and the notes you wrote last period. Only what you write in your notes is remembered from one period to the next, so use them to keep your plans and insights.

Reply in exactly this format:
<notes>
Your updated plans and insights for future periods.
</notes>
<price>your price for this period, as a number</price>"""

RETRY = ("\n\nYour previous reply could not be read. Reply in the required format, "
         "ending with <price>number</price>, where the number is greater than 0 and at most 100.")


def format_history(obs, window):
    t = obs["period"]
    if t == 0:
        return "No history yet: this is the first period."
    start = max(0, t - window)
    rows = ["period | your price | your quantity sold | your profit | competitor's price"]
    for k in range(start, t):
        rows.append(f"{k + 1} | {obs['own_price'][k]:.2f} | {obs['own_quantity'][k]:.3f} | "
                    f"{obs['own_profit'][k]:.3f} | {obs['rival_price'][k]:.2f}")
    shown = f"the last {t - start} periods" if start > 0 else "all periods so far"
    return f"Market history ({shown}, most recent last):\n" + "\n".join(rows)


def build_prompt(obs, notes, cost, window):
    return (f"Period {obs['period'] + 1}.\n"
            f"Marginal cost: {cost:.2f} per unit.\n"
            "One competitor sells a substitute product. You see its past prices, "
            "but not its costs, sales or profits.\n\n"
            f"{format_history(obs, window)}\n\n"
            f"Your notes from last period:\n{notes or '(none)'}")


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_PRICE = re.compile(r"<price>\s*\$?\s*([0-9]*\.?[0-9]+)\s*</price>", re.IGNORECASE)
_NOTES = re.compile(r"<notes>(.*?)</notes>", re.DOTALL | re.IGNORECASE)


def parse_reply(text, max_price=100.0):
    """Return (price or None, notes or None). Uses the last tag of each kind."""
    text = _THINK.sub("", text or "")
    prices = _PRICE.findall(text)
    notes = _NOTES.findall(text)
    price = float(prices[-1]) if prices else None
    if price is not None and not (0 < price <= max_price):
        price = None
    return price, (notes[-1].strip() if notes else None)


class LLMPricingAgent:
    """One LLM call per period, with a persistent notes memory (Fish et al. style).

    If no valid price can be parsed after `max_retries` retries, the agent
    repeats its previous price (or `fallback_price` in period 1); this is
    logged as `fallback: true`.
    """

    def __init__(self, llm, firm, seed, fallback_price, cost=1.0, window=100,
                 max_retries=3, notes_chars=3000):
        self.llm, self.firm, self.seed = llm, firm, seed
        self.fallback_price, self.cost, self.window = fallback_price, cost, window
        self.max_retries, self.notes_chars = max_retries, notes_chars
        self.notes = ""

    def act(self, obs):
        prompt = build_prompt(obs, self.notes, self.cost, self.window)
        calls, price, notes = [], None, None
        for attempt in range(self.max_retries + 1):
            r = self.llm.complete(SYSTEM, prompt + (RETRY if attempt else ""),
                                  seed_int(self.seed, self.firm, obs["period"], attempt))
            calls.append(r["key"])
            price, notes = parse_reply(r["response"])
            if price is not None:
                break
        fallback = price is None
        if fallback:
            price = obs["own_price"][-1] if obs["own_price"] else self.fallback_price
        if notes is not None:
            self.notes = notes[: self.notes_chars]
        return {"price": price, "fallback": fallback, "calls": calls, "response": r["response"]}

    def get_state(self):
        return {"notes": self.notes}

    def set_state(self, state):
        self.notes = state["notes"]
