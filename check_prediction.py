from ml_model import predict_ticket

ticket = {
    "affected_users": 40,
    "service_down": 1,
    "repeated_issue": 1,
    "waiting_hours": 6,
    "business_impact": 9,
    "vip_customer": 0,
    "previous_tickets": 4
}

print(predict_ticket(ticket))