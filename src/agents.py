"""Pricing agents.

An agent implements:
    act(obs) -> dict with at least {"price": float}; extra keys are logged.
    get_state() / set_state(state): JSON-serializable memory, logged every
        period so runs can resume.

`obs` holds only what the firm may see (Fish, Gonczarowski & Shorrer 2024):
    {"period": t, "own_price": [...], "own_quantity": [...],
     "own_profit": [...], "rival_price": [...]}   (all past periods)
LLM agents are added in Phase 1.
"""


class FixedPriceAgent:
    def __init__(self, price):
        self.price = float(price)

    def act(self, obs):
        return {"price": self.price}

    def get_state(self):
        return {}

    def set_state(self, state):
        pass
