# ReplenishLab Shadow (Odoo add-on)

Shows the order quantity a ReplenishLab policy server recommends beside
Odoo's own "To Order" quantity on the Replenishment screen.

**Status: runs on Odoo 20.0, on a demo database only.** It was installed in
Odoo 20.0 (build 20261203) with the Inventory and Purchase apps: the columns,
the daily refresh, the decision sent when a purchase order is confirmed, and
the fallback when the server is stopped all work there. It has not been used
on a real company's database, and Odoo 19 is expected to work but was not
tried. Try it on a copy of your database first.

## What it does

- Adds read-only columns to the Replenishment list: *Recommended*, *Flags*,
  and, hidden by default, *Classical rule*, *Why*, *Recommended by* and
  *Recommendation date*.
- Once a day, and on demand (select rules, then Action > Refresh
  recommendations), it sends each rule's figures to the server: stock on
  hand, what is on its way (confirmed receipts and requests for quotation),
  what is promised to customers and not yet delivered, the last 28 days of
  deliveries with the days that ended with an empty shelf, and Odoo's own
  quantity to order. The stock position it sends
  is the one Odoo's own forecast uses.
- When a purchase order is approved, it sends the ordered quantities to the
  server's decision log, with the order number and no user name.

## What it never does

- It never creates, changes or confirms a purchase order.
- It never changes a reordering rule's minimum, maximum or quantity to order.
  The only fields it writes are its own `rl_` columns.
- It sends data to the configured server address and nowhere else.
- It never puts an error on the planner's screen. If the server cannot be
  reached, the column shows Odoo's own quantity with the flag
  `server_unreachable`.

## Setting it up

1. Start a server on the machine that holds your calibrated profiles:
   `replenishlab serve RUN_FOLDER`.
2. Copy this folder into an add-ons path of Odoo 20 and install
   "ReplenishLab Shadow". It needs the Inventory and Purchase apps.
3. In Settings > Inventory > ReplenishLab, enter the server's address and,
   if the server was started with one, its token.

Items are matched by internal reference, as `replenishlab extract-odoo` names
them: a product without one is `odoo-<id>`.

## Limits

- One stock location: stock on hand is the product's total over the company's
  internal locations.
- The server must be of the same version as this module or newer: an older
  one refuses the days that ended with an empty shelf, and every rule then
  shows Odoo's own quantity.
- Odoo keeps no daily stock level. The days that ended with an empty shelf
  are worked out from the stock on hand today and the stock moves of the
  last 28 days; a stock count entered late is dated when it was entered, so
  the days before it may be marked wrongly.
- The manifest names no licence, which is not chosen yet. Odoo then assumes
  LGPL-3 and logs a warning.
