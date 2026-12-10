"""Where the policy server is: two settings under Inventory."""

from odoo import fields, models

from .stock_orderpoint import PARAMETER_TOKEN, PARAMETER_URL


class ResConfigSettings(models.TransientModel):
    _inherit = "res.config.settings"

    replenishlab_server_url = fields.Char(
        "Policy server address",
        config_parameter=PARAMETER_URL,
        help="For example http://127.0.0.1:8000. Item figures are sent to this address "
        "and nowhere else.",
    )
    replenishlab_token = fields.Char(
        "Policy server token",
        config_parameter=PARAMETER_TOKEN,
        help="The shared token the server was started with, if any.",
    )
