"""Explicit human demonstration curation. Raw traces are never relabelled."""
def options(records):
    return [dict(id=i,phase=r["phase"],success=bool(r["success"]),human=bool(r["human"]),
                 steps=int(r["steps"]),eligible=bool(r["success"] and r["steps"]>0))
            for i,r in enumerate(records)]

def select(records,ids):
    ids=list(ids)
    if any(type(i)!=int for i in ids) or len(set(ids))!=len(ids):
        raise ValueError("Invalid or duplicate phase selection")
    allowed={r["id"] for r in options(records) if r["eligible"]}
    if not set(ids)<=allowed:raise ValueError("Only physically completed, nonempty phases may be approved")
    if not ids:raise ValueError("Select at least one successful phase, or discard the attempt")
    return [records[i] for i in ids]

def full_eligible(row,records,ids):
    return bool(row["success"] and records and set(ids)==set(range(len(records)))
                and all(r["success"] and r["steps"]>0 for r in records))
