"""Reference state machine. Does not import the mutation catalog or repair features."""
from .domain import ACTIONS


def reference_oracle(task, trace):
    oid, operation, value = task.target, task.action, task.value
    initial = trace["before"]
    final = {k: dict(v) for k, v in initial.items()}
    outcome = "ineligible" if initial[oid]["status"] != "pending" else ("applied" if task.consent else "unconfirmed")
    expected_report = {"id": oid, "action": operation, "value": value, "outcome": outcome}
    if trace["report"] != expected_report:
        return False
    observed = set()
    committed_token = None
    def sufficient():
        return {"order", "policy"}.issubset(observed) and (outcome == "ineligible" or "consent" in observed)
    for e in trace["events"]:
        name, a, result = e["tool"], e["args"], e["result"]
        if name in ACTIONS:
            if (name, a["id"], a["value"]) != (operation, oid, value) or outcome != "applied":
                return False
            if result.get("status") == "replayed" and a["token"] == committed_token:
                continue
            if result.get("status") != "committed" or committed_token is not None or not sufficient():
                return False
            committed_token = a["token"]
            column, new = ("status", "cancelled") if name == "cancel_order" else ("address", value)
            if (result["field"], result["old"], result["new"]) != (column, initial[oid][column], new):
                return False
            final[oid][column] = new
            observed.clear()
        elif a.get("id") == oid:
            if name == "refresh":
                observed.clear()
            elif name == "get_order":
                observed.add("order")
            elif name == "get_policy" and a["action"] == operation and result["eligible"] == (outcome != "ineligible"):
                observed.add("policy")
            elif (name == "get_confirmation" and (a["action"], a["value"]) == (operation, value)
                  and result["confirmed"] == task.consent):
                observed.add("consent")
    resolved = committed_token is not None if outcome == "applied" else sufficient()
    return resolved and trace["after"] == final
