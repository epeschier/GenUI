import sqlite3

con = sqlite3.connect(r"f:\GenUI\data\northwind.db")
rows = con.execute(
    "SELECT ShipperID, CompanyName, Phone FROM Shippers"
).fetchall()
for r in rows:
    print(r)
