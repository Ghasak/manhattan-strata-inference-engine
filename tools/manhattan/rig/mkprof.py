# Build a candidate profile from the live one: change ONLY exe, log, _ticket, _note, and append extra args (machine-checked).
# usage: mkprof.py <src strata.json> <dst strata.json> <exe> <log> <ticket text> <note text> [extra arg ...]
import json, sys
src, dst, exe, log, ticket, note = sys.argv[1:7]
extra = sys.argv[7:]
p = json.load(open(src))
q = json.loads(json.dumps(p))
q["exe"], q["log"], q["_ticket"], q["_note"] = exe, log, ticket, note
for a in extra:
    assert a not in q["args"] or not a.startswith("--"), f"flag already present: {a}"
q["args"] += extra
json.dump(q, open(dst, "w"), indent=2)
diff = sorted(k for k in set(p) | set(q) if p.get(k) != q.get(k))
print("changed keys:", diff, "| args added:", [a for a in q["args"] if a not in p["args"]],
      "| args removed:", [a for a in p["args"] if a not in q["args"]], "| old args kept in order:", q["args"][:len(p["args"])] == p["args"])
assert set(diff) <= {"exe", "log", "_ticket", "_note", "args"}, diff
