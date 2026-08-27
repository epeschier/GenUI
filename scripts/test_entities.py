import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import entities

specs = entities.load_entities()
print("loaded:", sorted(specs))

sh = specs["Shippers"]
pr = specs["Products"]

cases = [
    ("shippers list", "SELECT CompanyName, Phone FROM Shippers", ["CompanyName", "Phone"]),
    ("shippers star", "SELECT * FROM Shippers", ["ShipperID", "CompanyName", "Phone"]),
    ("join supplier (None)", "SELECT p.ProductName, s.CompanyName FROM Products p JOIN Suppliers s ON p.SupplierID = s.SupplierID", ["ProductName", "CompanyName"]),
    ("revenue join (None)", 'SELECT p.ProductName, SUM(od.UnitPrice * od.Quantity) AS Revenue FROM Products p JOIN "Order Details" od ON p.ProductID = od.ProductID GROUP BY p.ProductName', ["ProductName", "Revenue"]),
    ("products list", "SELECT ProductName, UnitPrice, UnitsInStock FROM Products", ["ProductName", "UnitPrice", "UnitsInStock"]),
    ("products star (None)", "SELECT * FROM Products", ["ProductID", "ProductName", "SupplierID", "CategoryID", "QuantityPerUnit", "UnitPrice", "UnitsInStock", "UnitsOnOrder", "ReorderLevel", "Discontinued"]),
]

for name, sql, cols in cases:
    res = entities.detect_entity(specs, sql, cols)
    print(f"{name}: {res.table if res else None}")

print("project_list shippers:", entities.project_list(sh, ["Phone", "CompanyName"]))
print("project_detail shippers:", entities.project_detail(sh, ["ShipperID", "CompanyName", "Phone"]))
print("project_detail products (fallback):", entities.project_detail(pr, ["ProductName", "UnitPrice"]))
