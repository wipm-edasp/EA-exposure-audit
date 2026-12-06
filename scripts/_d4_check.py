import os
import sqlite3

p = os.environ.get("D4_INDEX_DB", "pdb.sqlite")
con = sqlite3.connect(p)
cur = con.cursor()
try:
    print("integrity:", cur.execute("PRAGMA integrity_check").fetchone())
except Exception as e:
    print("ERR integrity:", e)
try:
    print("rows:", cur.execute("SELECT COUNT(*) FROM datapoints").fetchone())
except Exception as e:
    print("ERR count:", e)
try:
    print("sample:", cur.execute("SELECT id, release_date FROM datapoints LIMIT 3").fetchall())
except Exception as e:
    print("ERR sample:", e)
