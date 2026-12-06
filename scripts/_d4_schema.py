"""What is actually in the OpenFold3 index? Full schema + samples."""
import os
import sqlite3

P = os.environ.get("D4_INDEX_DB_AWS", "pdb_aws.sqlite")
con = sqlite3.connect(P)
cur = con.cursor()

print("== tables ==")
for (name, sql) in cur.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name").fetchall():
    print("\n---", name)
    print(sql[:600])
    try:
        n = cur.execute("SELECT COUNT(*) FROM %s" % name).fetchone()[0]
        print("rows:", n)
        cols = [c[1] for c in cur.execute("PRAGMA table_info(%s)" % name).fetchall()]
        print("cols:", cols)
        for row in cur.execute("SELECT * FROM %s LIMIT 2" % name):
            print("  sample:", str(row)[:300])
    except Exception as e:
        print("ERR", e)

print("\n== indexes ==")
for row in cur.execute("SELECT name, tbl_name FROM sqlite_master WHERE type='index'"):
    print(row)
