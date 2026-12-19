import handlers

ROUTES = {
    ('GET', '/orders'): (handlers.list_orders, 'user'),
    ('POST', '/orders'): (handlers.create_order, 'user'),
    ('POST', '/orders/refund'): (handlers.refund_order, 'user'),
    ('GET', '/reports'): (handlers.list_orders, 'admin'),
}
