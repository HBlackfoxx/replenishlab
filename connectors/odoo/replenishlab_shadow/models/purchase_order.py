"""Tell the policy server what the planner ordered (FR-SRV-03).

When a purchase order is approved, the quantity of each line goes to the
server's decision log, linked to the recommendation the item had at that
moment. The order itself is never touched: this code runs after Odoo has
done its own work, reads the lines, and cannot make the approval fail.
"""

import logging

from odoo import models

from .. import client

_logger = logging.getLogger(__name__)


class PurchaseOrder(models.Model):
    _inherit = "purchase.order"

    def button_approve(self, force=False):
        result = super().button_approve(force=force)
        try:
            self._rl_send_decisions()
        except Exception as error:
            _logger.warning("ReplenishLab: the decision could not be logged (%s)", error)
        return result

    def _rl_send_decisions(self):
        """Send the lines of the orders that are now confirmed. No user is named."""
        lines = self.filtered(lambda order: order.state == "purchase").mapped("order_line")
        lines = lines.filtered(lambda line: line.product_id and line.product_id.is_storable)
        if not lines:
            return 0
        rules = self.env["stock.warehouse.orderpoint"]
        names = rules._rl_item_ids(lines.mapped("product_id"))
        recommended = {}
        for rule in rules.search(
            [("product_id", "in", lines.mapped("product_id").ids)], order="id"
        ):
            recommended.setdefault(rule.product_id.id, rule.rl_recommendation_id)
        decisions = [
            client.decision(
                names[line.product_id.id],
                line.product_uom_qty,
                recommended.get(line.product_id.id),
                line.order_id.name,
            )
            for line in lines
        ]
        url, token = rules._rl_server()
        return client.send_decisions(url, token, decisions)
