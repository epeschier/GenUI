---
entity: Products
table: Products
id: ProductID
list_editable: false
display:
  list:
    - {col: ProductName, label: Product}
    - {col: UnitPrice, label: Price}
    - {col: UnitsInStock, label: Units in stock}
edit:
  editable:
    - {col: UnitPrice, type: number, label: Price, min: 0}
    - {col: UnitsInStock, type: integer, label: Units in stock, min: 0}
  readonly:
    - ProductID
    - ProductName
    - SupplierID
    - CategoryID
---

# Products

When the user asks for a **list of products**, show `ProductName`, `UnitPrice`
and `UnitsInStock` (product, price, units in stock).

Rows in the product list are **not editable** (`list_editable: false`): no
"Edit" button is shown in the list. (Changing product data still works through
natural-language update requests.)
