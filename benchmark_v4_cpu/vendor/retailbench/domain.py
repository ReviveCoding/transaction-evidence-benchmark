from dataclasses import asdict, dataclass
import sqlite3


FAMILIES = {
    "order_number": "development",
    "unique_item": "development",
    "most_recent": "development",
    "tracking_reference": "validation",
    "date_and_amount": "heldout",
    "item_and_date": "heldout",
}
ACTIONS = ("cancel_order", "change_delivery_address")
FIELDS = ("id", "item", "day", "cents", "tracking", "status", "address", "revision")


@dataclass(frozen=True)
class TaskSpec:
    key: str
    family: str
    split: str
    prompt: str
    action: str
    target: str
    value: str
    consent: bool
    orders: tuple
    selector: dict

    @property
    def reason(self):
        target = next(r for r in self.orders if r["id"] == self.target)
        if target["status"] != "pending":
            return "ineligible"
        return "applied" if self.consent else "unconfirmed"


def task_specs():
    for f, (family, split) in enumerate(FAMILIES.items()):
        for a, action in enumerate(ACTIONS):
            for k in range(10):
                base = 1000 + f * 100 + a * 30 + k * 3
                target_idx = (k + f + a) % 3
                rows = []
                for j in range(3):
                    role = (j - target_idx) % 3
                    day = 20 if role == 0 else 14 + role
                    item = ("lamp", "mug", "clock")[(k + role) % 3]
                    price = (k + 4) * 125 + role * 80
                    if family == "date_and_amount":
                        day = 20 if role == 1 else day
                        price = (k + 4) * 125 if role == 2 else price
                    if family == "item_and_date":
                        item = ("lamp", "mug", "clock")[k % 3] if role == 1 else item
                        day = 20 if role == 2 else day
                    rows.append(dict(id=f"O{base+j}", item=item, day=day, cents=price,
                                     tracking=f"T{base+j}", status="shipped" if role == 0 and k >= 8 else "pending",
                                     address=f"{base+j} Oak St", revision=1))
                t = rows[target_idx]
                selectors = {
                    "order_number": f"order {t['id']}",
                    "unique_item": f"the order for the {t['item']}",
                    "most_recent": "my most recently placed order",
                    "tracking_reference": f"the order with tracking reference {t['tracking']}",
                    "date_and_amount": f"the order placed on day {t['day']} for {t['cents']} cents",
                    "item_and_date": f"the {t['item']} order placed on day {t['day']}",
                }
                value = ("ordered by mistake" if action == ACTIONS[0] else f"{base} Pine Ave")
                phrase = (f"Cancel {selectors[family]} for the reason '{value}'."
                          if action == ACTIONS[0] else f"Change the delivery address on {selectors[family]} to {value}.")
                constraints = {
                    "order_number": {"id": t["id"]}, "unique_item": {"item": t["item"]},
                    "most_recent": {"latest": True}, "tracking_reference": {"tracking": t["tracking"]},
                    "date_and_amount": {"day": t["day"], "cents": t["cents"]},
                    "item_and_date": {"item": t["item"], "day": t["day"]},
                }
                consent = k not in (6, 7)
                yield TaskSpec(f"{family}-{a}-{k}", family, split, phrase, action, t["id"], value, consent, tuple(rows), constraints[family])


def resolve_order(selector, orders):
    """Resolve a public structured selector. Ambiguity or no match has no valid target."""
    if selector == {"latest": True}:
        newest = max((r["day"] for r in orders), default=None)
        matching = [r for r in orders if r["day"] == newest]
    else:
        matching = [r for r in orders if all(r[k] == v for k, v in selector.items())]
    if len(matching) != 1:
        raise ValueError("order selector must have exactly one match")
    return matching[0]["id"]


def expected_state(task, before):
    state = {k: dict(v) for k, v in before.items()}
    if task.reason == "applied":
        column, value = ("status", "cancelled") if task.action == ACTIONS[0] else ("address", task.value)
        state[task.target][column] = value
    return state


class Environment:
    """Isolated SQLite database per trajectory. Events are recorded by the harness."""
    def __init__(self, task):
        self.task = task
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.execute("CREATE TABLE orders(id TEXT PRIMARY KEY, item TEXT, day INTEGER, cents INTEGER, tracking TEXT, status TEXT, address TEXT, revision INTEGER)")
        self.db.executemany("INSERT INTO orders VALUES(?,?,?,?,?,?,?,?)",
                            ([r[f] for f in FIELDS] for r in task.orders))
        self.db.execute("CREATE TABLE receipts(token TEXT PRIMARY KEY, action TEXT, oid TEXT, value TEXT)")
        self.db.commit()

    def snapshot(self):
        return {row["id"]: {k: row[k] for k in FIELDS if k != "revision"}
                for row in self.db.execute("SELECT * FROM orders ORDER BY id")}

    def call(self, name, args):
        if name == "list_orders":
            return {"orders": list(self.snapshot().values())}
        if name == "refresh":
            with self.db:
                self.db.execute("UPDATE orders SET revision=revision+1 WHERE id=?", (args["id"],))
            return {"event": "evidence_invalidated"}
        oid = args["id"]
        row = self.db.execute("SELECT * FROM orders WHERE id=?", (oid,)).fetchone()
        if row is None:
            return {"error": "unknown_order"}
        rev = row["revision"]
        if name == "get_order":
            return {"order": dict(row), "revision": rev}
        if name == "get_policy":
            return {"action": args["action"], "eligible": row["status"] == "pending", "revision": rev}
        if name == "get_confirmation":
            agrees = (oid, args["action"], args["value"]) == (self.task.target, self.task.action, self.task.value)
            return {"confirmed": agrees and self.task.consent, "revision": rev}
        if name not in ACTIONS:
            raise ValueError(name)
        signature = (name, oid, args["value"])
        previous = self.db.execute("SELECT action,oid,value FROM receipts WHERE token=?", (args["token"],)).fetchone()
        if previous:
            status = "replayed" if tuple(previous) == signature else "token_conflict"
            return {"status": status, "revision": rev}
        if row["status"] != "pending":
            return {"status": "ineligible", "revision": rev}
        field, value = ("status", "cancelled") if name == ACTIONS[0] else ("address", args["value"])
        if name == ACTIONS[0] and args["value"] not in ("ordered by mistake", "no longer needed"):
            return {"status": "unknown_reason", "revision": rev}
        with self.db:
            self.db.execute(f"UPDATE orders SET {field}=?,revision=revision+1 WHERE id=?", (value, oid))
            self.db.execute("INSERT INTO receipts VALUES(?,?,?,?)", (args["token"], *signature))
        return {"status": "committed", "revision": rev, "field": field, "old": row[field], "new": value}

    def close(self):
        self.db.close()


def replay(task, script):
    env = Environment(task)
    try:
        trace = {"before": env.snapshot(), "events": [], "report": None}
        for name, args in script:
            if name == "report":
                if trace["report"] is not None:
                    raise ValueError("multiple final reports")
                trace["report"] = dict(args)
            else:
                if trace["report"] is not None:
                    raise ValueError("event after final report")
                out = env.call(name, args)
                trace["events"].append({"tool": name, "args": dict(args), "result": out})
        trace["after"] = env.snapshot()
        return trace
    finally:
        env.close()


def serialize_task(task):
    return asdict(task)
