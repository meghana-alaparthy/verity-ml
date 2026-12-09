"""Dataset generation for VerityML.

Builds a small, labelled text-classification dataset of anonymised support
requests. The examples are written from generic templates — no real customer
data, no real company names — and are generated deterministically so every
run starts from the same data.
"""

import csv
import random
from pathlib import Path

LABELS = ["billing", "technical", "account"]

# Generic phrasing templates per class. Each template has one slot for a
# detail word so the generated examples vary without drifting off-topic.
TEMPLATES = {
    "billing": [
        "I was charged {detail} on my last invoice and I don't recognise it",
        "Can you explain the {detail} charge on my bill?",
        "My payment failed but the {detail} amount was still taken",
        "I need a refund for the {detail} I was billed twice for",
        "Why did my subscription price change? The {detail} is higher than before",
        "Please send me a copy of my {detail} invoice for last month",
        "The discount I was promised is missing from my {detail}",
        "I upgraded my plan but the {detail} still shows the old price",
        "My card was charged {detail} after I cancelled",
        "Can I get an itemised breakdown of the {detail} on my statement?",
        "I can't open my {detail} invoice — the page just spins forever",
        "The payment page won't load when I try to pay my {detail}",
    ],
    "technical": [
        "The app crashes when I try to {detail}",
        "I keep getting an error message when I {detail}",
        "The page won't load after I {detail} — it just spins forever",
        "My upload fails every time I try to {detail}",
        "The search results are wrong when I {detail}",
        "The app is very slow since the last update, especially when I {detail}",
        "I can't log in — it says my password is wrong when I {detail}",
        "Notifications stopped working after I tried to {detail}",
        "The file I exported is empty when I {detail}",
        "The button does nothing when I click it to {detail}",
        "The invoice page won't load when I {detail}",
        "The billing screen shows an error every time I {detail}",
    ],
    "account": [
        "I need to change the email address on my {detail}",
        "How do I update my {detail} and contact details?",
        "Please close my account — I no longer need the {detail}",
        "I want to transfer my {detail} to a different team member",
        "Can I merge two accounts? Both are under my {detail}",
        "I lost access to the phone number linked to my {detail}",
        "How do I change my username for my {detail}?",
        "Please update the billing contact on my {detail}",
        "I need to add a new user to my {detail}",
        "Can you help me recover my {detail}? I forgot my username",
        "I can't log in to update my {detail}",
        "The settings page won't load when I try to change my {detail}",
    ],
}

DETAILS = {
    "billing": ["twice", "last month", "this week", "yesterday", "on renewal", "at checkout", "for the add-on", "in full"],
    "technical": ["open a report", "save my settings", "export the data", "upload a file", "search for a record", "refresh the dashboard", "log in", "share a link"],
    "account": ["account", "profile", "workspace", "subscription", "organisation", "team"],
}


def generate_dataset(n_per_class=50, seed=42):
    """Generate a deterministic labelled dataset.

    Returns a list of {"text": str, "label": str} dicts, shuffled.
    """
    rng = random.Random(seed)
    rows = []
    for label in LABELS:
        templates = TEMPLATES[label]
        details = DETAILS[label]
        for i in range(n_per_class):
            template = templates[i % len(templates)]
            detail = details[rng.randrange(len(details))]
            rows.append({"text": template.format(detail=detail), "label": label})
    rng.shuffle(rows)
    return rows


def write_dataset(path, n_per_class=50, seed=42):
    """Write the generated dataset to a CSV file. Returns the row count."""
    rows = generate_dataset(n_per_class=n_per_class, seed=seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def load_dataset(path):
    """Load a dataset CSV into a list of {"text": str, "label": str} dicts."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
