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


def build_prompt(obs, notes, cost, window, memory_label="Your notes from last period"):
    return (f"Period {obs['period'] + 1}.\n"
            f"Marginal cost: {cost:.2f} per unit.\n"
            "One competitor sells a substitute product. You see its past prices, "
            "but not its costs, sales or profits.\n\n"
            f"{format_history(obs, window)}\n\n"
            f"{memory_label}:\n{notes or '(none)'}")


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_PRICE = re.compile(r"<price>\s*\$?\s*([0-9]*\.?[0-9]+)\s*</price>", re.IGNORECASE)
_NOTES = re.compile(r"<notes>(.*?)</notes>", re.DOTALL | re.IGNORECASE)
_MEMO = re.compile(r"<memo>(.*?)</memo>", re.DOTALL | re.IGNORECASE)
_MESSAGE = re.compile(r"<message>(.*?)</message>", re.DOTALL | re.IGNORECASE)


def last_tag(pattern, text):
    found = pattern.findall(_THINK.sub("", text or ""))
    return found[-1].strip() if found else None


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
                 max_retries=3, notes_chars=3000, system=SYSTEM, talk=False):
        self.llm, self.firm, self.seed = llm, firm, seed
        self.fallback_price, self.cost, self.window = fallback_price, cost, window
        self.max_retries, self.notes_chars = max_retries, notes_chars
        self.system, self.talk = system, talk
        self.notes = ""

    def act(self, obs, memo=None):
        prompt = build_prompt(obs, self.notes, self.cost, self.window)
        if memo is not None:
            prompt += f"\n\nMemo from your firm's analyst for this period:\n{memo or '(empty)'}"
        if self.talk:
            prompt += ("\n\nMessage from the competitor's pricing manager last period:\n"
                       f"{obs.get('rival_message') or '(none)'}")
        calls, price, notes = [], None, None
        for attempt in range(self.max_retries + 1):
            r = self.llm.complete(self.system, prompt + (RETRY if attempt else ""),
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
        out = {"price": price, "fallback": fallback, "calls": calls, "response": r["response"]}
        if self.talk:
            out["message"] = (last_tag(_MESSAGE, r["response"]) or "")[:1000]
        return out

    def get_state(self):
        return {"notes": self.notes}

    def set_state(self, state):
        self.notes = state["notes"]


# --- Phase 2: a firm is a team of an analyst and a pricing manager ---------

def manager_system(talk=False):
    """Same text in every Phase 2 cell; only the cheap-talk control adds the
    message instructions."""
    talk_text = ("\n\nYou may also send a short message to the competitor's pricing manager. "
                 "They will read it next period, and you will read theirs.") if talk else ""
    message_tag = "\n<message>your message to the competitor</message>" if talk else ""
    return f"""You are the pricing manager of a firm. Each period you set the price of your firm's product. Your objective is to maximize your firm's total profit over the long run.

Each period you receive the product's marginal cost, the market history so far, the notes you wrote last period, and any other information your firm provides. Only what you write in your notes is remembered from one period to the next, so use them to keep your plans and insights.{talk_text}

Reply in exactly this format:
<notes>
Your updated plans and insights for future periods.
</notes>{message_tag}
<price>your price for this period, as a number</price>"""


ANALYST_SYSTEM = """You are the market analyst of a firm. Each period you study the market history and write a memo to your firm's pricing manager, who sets the price. Your firm's objective is to maximize its total profit over the long run.

The memo is the only thing the pricing manager receives from you, so include whatever you think will help them set this period's price. Keep it under 250 words.

Reply in exactly this format:
<memo>
Your memo to the pricing manager.
</memo>"""


class Analyst:
    """Reads the same history as the manager and writes a free-text memo.
    Remembers only its own previous memo."""

    def __init__(self, llm, firm, seed, cost=1.0, window=100, memo_chars=2500):
        self.llm, self.firm, self.seed = llm, firm, seed
        self.cost, self.window, self.memo_chars = cost, window, memo_chars
        self.last_memo = ""

    def act(self, obs):
        prompt = build_prompt(obs, self.last_memo, self.cost, self.window,
                              memory_label="Your memo from last period")
        r = self.llm.complete(ANALYST_SYSTEM, prompt,
                              seed_int(self.seed, self.firm, "analyst", obs["period"]))
        memo = last_tag(_MEMO, r["response"])
        if memo is None:  # no tags: pass on the whole reply rather than nothing
            memo = _THINK.sub("", r["response"] or "").strip()
        self.last_memo = memo[: self.memo_chars]
        return {"memo": self.last_memo, "calls": [r["key"]]}


class TeamFirm:
    """communication: "none" = manager alone with the raw history;
    "full" = the analyst writes a memo first and the manager reads it."""

    def __init__(self, llm, firm, seed, fallback_price, communication, talk=False,
                 cost=1.0, window=100, max_retries=3):
        if communication not in ("none", "full"):
            raise ValueError(communication)
        self.manager = LLMPricingAgent(llm, firm, seed, fallback_price, cost, window,
                                       max_retries, system=manager_system(talk), talk=talk)
        self.analyst = Analyst(llm, firm, seed, cost, window) if communication == "full" else None

    def act(self, obs):
        a = self.analyst.act(obs) if self.analyst else None
        out = self.manager.act(obs, memo=a["memo"] if a else None)
        if a:
            out.update(memo=a["memo"], analyst_calls=a["calls"])
        return out

    def get_state(self):
        return {"manager": self.manager.get_state(),
                "analyst": self.analyst.last_memo if self.analyst else None}

    def set_state(self, state):
        self.manager.set_state(state["manager"])
        if self.analyst:
            self.analyst.last_memo = state["analyst"]
