import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import entities
from guard import parse_update, sql_literal

specs = entities.load_entities()

# 1) parse_update
for sql in [
    "UPDATE Shippers SET Phone = '(555) 123-5050' WHERE ShipperID = 3",
    "UPDATE Products SET UnitPrice = 25, UnitsInStock = 10 WHERE ProductID = 1",
    'UPDATE "Order Details" SET Quantity = 5 WHERE OrderID = 1 AND ProductID = 2',
]:
    print("parse:", parse_update(sql))

# 2) allowlist
print("allowed phone:", entities.check_update_allowed(specs, "UPDATE Shippers SET Phone = '123' WHERE ShipperID = 3"))
print("reject name:", entities.check_update_allowed(specs, "UPDATE Shippers SET CompanyName = 'X' WHERE ShipperID = 3"))
print("reject price+name:", entities.check_update_allowed(specs, "UPDATE Products SET UnitPrice = 5, ProductName = 'X' WHERE ProductID = 1"))
print("no-spec table (allowed):", entities.check_update_allowed(specs, "UPDATE Categories SET CategoryName = 'X' WHERE CategoryID = 1"))

# 3) build_edit_form_data (read-only fetch, safe on real DB)
db = str(Path(__file__).resolve().parent.parent / "data" / "northwind.db")
form = entities.build_edit_form_data(specs, "UPDATE Shippers SET Phone = '(555) 999-0000' WHERE ShipperID = 3", db)
print("shipper form:")
for k, v in (form or {}).items():
    print("  ", k, "=", v)

form2 = entities.build_edit_form_data(specs, "UPDATE Products SET UnitPrice = 25 WHERE ProductID = 1", db)
print("product form:")
for k, v in (form2 or {}).items():
    print("  ", k, "=", v)

# multi-row -> None
form3 = entities.build_edit_form_data(specs, "UPDATE Products SET UnitPrice = 25 WHERE UnitPrice > 100", db)
print("multi-row form (None expected):", form3)

# sql_literal
print("literals:", sql_literal("a'b"), sql_literal(12), sql_literal(2.5), sql_literal(True), sql_literal(None))
