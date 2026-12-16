"""Recover the archived F5 candidate order using the generator's schema and saved gold IDs."""


def f5_sentinels(records):
    schema = {"policy_conflict": ("gold", "ABCD"), "code_state": ("final", "PQRS")}
    lookup = {}
    for r in records:
        field, labels = schema[r["domain"]]
        symbol = r["meta"][field]
        token = int(r["gold_token_id"])
        if symbol not in labels or lookup.setdefault(symbol, token) != token:
            raise ValueError("Ambiguous F5 gold labels")
    return [dict(r, candidate_ids=[lookup[k] for k in schema[r["domain"]][1]]) for r in records]
