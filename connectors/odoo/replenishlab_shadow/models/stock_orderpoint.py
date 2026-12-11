"""Recommendations beside Odoo's own quantity on the replenishment screen (FR-SRV-05).

The only fields this module ever writes are its own ``rl_`` columns on
reordering rules. It never changes a rule's minimum, maximum or quantity to
order, and it never creates, changes or confirms a purchase order.
"""

import logging
from collections import defaultdict

from odoo import api, fields, models

from .. import client

_logger = logging.getLogger(__name__)

PARAMETER_URL = "replenishlab_shadow.server_url"
PARAMETER_TOKEN = "replenishlab_shadow.token"
OPEN_STATES = ("waiting", "confirmed", "partially_available", "assigned")
REQUEST_STATES = ("draft", "sent", "to approve")


class StockWarehouseOrderpoint(models.Model):
    _inherit = "stock.warehouse.orderpoint"

    rl_recommended_qty = fields.Float(
        "Recommended",
        readonly=True,
        copy=False,
        help="Quantity recommended by the ReplenishLab policy server. Advice only: "
        "nothing is ordered from it.",
    )
    rl_has_recommendation = fields.Boolean(readonly=True, copy=False)
    rl_reference_qty = fields.Float(
        "Classical rule",
        readonly=True,
        copy=False,
        help="What the tuned classical rule would order in the same situation.",
    )
    rl_source = fields.Char("Recommended by", readonly=True, copy=False)
    rl_flags = fields.Char("Flags", readonly=True, copy=False)
    rl_explanation = fields.Text("Why", readonly=True, copy=False)
    rl_recommendation_id = fields.Char(readonly=True, copy=False)
    rl_updated_at = fields.Datetime("Recommendation date", readonly=True, copy=False)

    @api.model
    def _rl_server(self):
        """The server's address and token, from the settings."""
        parameters = self.env["ir.config_parameter"].sudo()
        # Odoo 20 reads a text parameter with get_str; Odoo 19 with get_param.
        read = getattr(parameters, "get_str", None) or parameters.get_param
        return read(PARAMETER_URL) or "", read(PARAMETER_TOKEN) or ""

    @api.model
    def _rl_item_ids(self, products):
        """The item id of each product, as the extraction names it.

        The internal reference when there is one; ``odoo-<id>`` otherwise. Of
        several products sharing a reference, the oldest keeps it and the
        others get ``<reference>-<id>``.
        """
        codes = [code for code in products.mapped("default_code") if code and code.strip()]
        first = {}
        if codes:
            same = (
                self.env["product.product"]
                .with_context(active_test=False)
                .search([("default_code", "in", codes), ("is_storable", "=", True)], order="id")
            )
            for product in same:
                first.setdefault(product.default_code.strip(), product.id)
        names = {}
        for product in products:
            code = (product.default_code or "").strip()
            if not code:
                names[product.id] = f"odoo-{product.id}"
            elif first.get(code, product.id) == product.id:
                names[product.id] = code
            else:
                names[product.id] = f"{code}-{product.id}"
        return names

    def _rl_states(self, today):
        """One request item per rule, from the figures Odoo holds today."""
        products = self.mapped("product_id")
        names = self._rl_item_ids(products)

        incoming = defaultdict(list)
        moves = self.env["stock.move"].search(
            [
                ("product_id", "in", products.ids),
                ("state", "in", OPEN_STATES),
                ("location_dest_id.usage", "=", "internal"),
                ("location_id.usage", "!=", "internal"),
            ]
        )
        for move in moves:
            expected = move.date.date() if move.date else None
            incoming[move.product_id.id].append((move.product_qty, expected))
        # Requests for quotation not yet confirmed count too, as in Odoo's own forecast:
        # otherwise a quantity a planner has just asked a vendor for would be recommended
        # a second time.
        requested = self.env["purchase.order.line"].search(
            [
                ("product_id", "in", products.ids),
                ("order_id.state", "in", REQUEST_STATES),
            ]
        )
        for line in requested:
            expected = line.date_planned.date() if line.date_planned else None
            incoming[line.product_id.id].append((line.product_uom_qty, expected))

        # Everything that entered or left the internal locations over the last weeks:
        # the part exchanged with customers is the sales, and the whole tells what was
        # on hand at the end of each day.
        sold, moved = defaultdict(list), defaultdict(list)
        since = fields.Date.subtract(today, days=client.SALES_DAYS)
        lines = self.env["stock.move.line"].search(
            [
                ("product_id", "in", products.ids),
                ("state", "=", "done"),
                ("date", ">=", fields.Datetime.to_datetime(since)),
                "|",
                "&",
                ("location_id.usage", "=", "internal"),
                ("location_dest_id.usage", "!=", "internal"),
                "&",
                ("location_id.usage", "!=", "internal"),
                ("location_dest_id.usage", "=", "internal"),
            ]
        )
        for line in lines:
            day, quantity = line.date.date(), line.quantity_product_uom
            leaving = line.location_id.usage == "internal"
            moved[line.product_id.id].append((day, -quantity if leaving else quantity))
            other = line.location_dest_id.usage if leaving else line.location_id.usage
            if other == "customer":
                sold[line.product_id.id].append((day, quantity if leaving else -quantity))

        states = {}
        for rule in self:
            product = rule.product_id
            states[rule.id] = client.item_state(
                names[product.id],
                today,
                product.qty_available,
                incoming[product.id],
                client.daily_sales(sold[product.id], today),
                rule.qty_to_order,
                product.outgoing_qty,
                client.empty_days(product.qty_available, moved[product.id], today),
            )
        return states

    def _rl_refresh(self):
        """Ask the server about these rules and store its answer on them.

        Whatever goes wrong, the rules get Odoo's own quantity with a flag:
        the planner's screen never shows an error because of this module.
        """
        if not self:
            return True
        now = fields.Datetime.now()
        try:
            states = self._rl_states(fields.Date.context_today(self))
            url, token = self._rl_server()
            answers = client.fetch_recommendations(url, token, list(states.values()))
        except Exception as error:
            _logger.warning("ReplenishLab: no recommendation could be fetched (%s)", error)
            for rule in self:
                rule.write(client.fallback_values(rule.qty_to_order, now))
            return False
        for rule in self:
            answer = answers.get(states[rule.id]["item_id"])
            if answer is None:
                rule.write(client.fallback_values(rule.qty_to_order, now, client.FLAG_NO_ANSWER))
            else:
                rule.write(client.rule_values(answer, now))
        return True

    @api.model
    def _rl_cron_refresh(self):
        """Scheduled: refresh every active rule of a storable product."""
        rules = self.search([("product_id.is_storable", "=", True)])
        rules._rl_refresh()

    def action_rl_refresh(self):
        """The button of the replenishment screen: refresh the selected rules now."""
        self._rl_refresh()
        return True
