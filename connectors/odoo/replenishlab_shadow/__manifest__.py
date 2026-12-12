{
    "name": "ReplenishLab Shadow",
    "version": "20.0.1.1.0",
    "summary": "Order recommendations from a ReplenishLab policy server, beside Odoo's own",
    "description": """
Shows, on the Replenishment screen, the quantity a ReplenishLab policy server
recommends for each reordering rule, next to Odoo's own "To Order" quantity,
with the classical rule's quantity, flags and a one-sentence explanation.

Advice only. The module never creates, changes or confirms a purchase order
and never changes a reordering rule. It writes its own columns and nothing
else. When a purchase order is approved, the ordered quantities are sent to
the server's decision log, without any user name.
""",
    "author": "ReplenishLab",
    # Apache-2.0, the licence of the whole project; the text is in LICENSE beside this file.
    "license": "Other OSI approved licence",
    "category": "Supply Chain/Inventory",
    "depends": ["stock", "purchase"],
    "data": [
        "data/ir_cron.xml",
        "views/stock_orderpoint_views.xml",
        "views/res_config_settings_views.xml",
    ],
    "installable": True,
    "application": False,
}
