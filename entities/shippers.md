---
entity: Shippers
table: Shippers
id: ShipperID
list_editable: true
display:
  list:
    - {col: CompanyName, label: Shipper}
    - {col: Phone, label: Phone number}
  detail:
    - CompanyName
    - Phone
edit:
  editable:
    - {col: Phone, type: text, label: Phone number, required: true}
  readonly:
    - ShipperID
    - CompanyName
---

# Shippers

When the user asks for a **list of shippers**, always include `CompanyName` and
`Phone` — the phone number must not be left out.

Rows in the shipper list **are editable** (`list_editable: true`): the list
shows an "Edit" button per row that opens a popup. Only the **phone number** is
editable; the **name** (`CompanyName`) and `ShipperID` are read-only.
