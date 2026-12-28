"""Build data/splits/train_all.csv = train + val + guard-band union (7246 rows).

Deterministic: deduplicates by ID (asserting identical rows on conflicts),
sorts by numeric ID, and asserts the result exactly equals the ID set/order
of data/raw/train/Train.csv. Split inputs come from
tools/create_id_block_split.py (seed 42 defaults). See REPRODUCE.md.
Run: py tools/make_train_all.py
"""
import csv, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sources = [root/"data/splits/train.csv", root/"data/splits/val.csv", root/"data/splits/excluded_guard_band.csv"]
rows={}; header=None; counts={}
for p in sources:
    with open(p, newline='', encoding='utf-8') as f:
        r=csv.DictReader(f)
        if header is None: header=r.fieldnames
        else: assert r.fieldnames==header, (r.fieldnames, header)
        n=0
        for row in r:
            n+=1
            i=row['ID']
            if i in rows:
                assert rows[i]==row, f"conflicting row for {i}"
            else:
                rows[i]=row
        counts[p.name]=n
print("counts", counts, "dedup_total", len(rows))
assert len(rows)==7246, len(rows)
def num(i):
    return int(i.split('_')[-1])
sorted_ids=sorted(rows.keys(), key=num)
out=root/"data/splits/train_all.csv"
with open(out,'w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f, fieldnames=header); w.writeheader()
    for i in sorted_ids: w.writerow(rows[i])
train_raw=root/"data/raw/train/Train.csv"
with open(train_raw, newline='', encoding='utf-8') as f:
    r=list(csv.DictReader(f))
raw_ids=[x['ID'] for x in r]
assert set(sorted_ids)==set(raw_ids), "ID set mismatch vs Train.csv"
assert sorted_ids==raw_ids, "order mismatch vs Train.csv (numeric sort vs raw order)"
print(f"ASSERT_OK rows={len(sorted_ids)} id_set==Train.csv order==Train.csv header={header} out={out}")
for name, n in counts.items(): print(f"{name}: {n}")
