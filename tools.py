import requests
from ml_model import predict_ticket
from llm import call_llm

def explain_prediction_with_llm(result):
    messages = [
        {
            "role": "system",
            "content": """
You explain a machine learning decision to a normal end user.
The prediction was made by a machine learning model.
The reasons were produced by LIME.
Write ONE short and clear paragraph explaining why the model made this prediction.
Rules:
- Use simple everyday English.
- Do not use Markdown.
- Do not use **, #, tables, bullets, or lists.
- Do not show raw LIME feature conditions.
- Do not show mathematical contribution values.
- Do not say "LIME says".
- Do not invent any reason.
- Use only the prediction and reasons provided.
- Explain the important factors naturally.
- Maximum 4 sentences.
"""
        },
        {
            "role": "user",
            "content": f"""
Prediction: {result["prediction"]}

LIME reasons:
{result["reasons"]}
"""
        }
    ]
    response = call_llm(messages)
    return response.choices[0].message.content.strip()

def predict_support_priority(affected_users, service_down, repeated_issue, waiting_hours, business_impact, vip_customer, previous_tickets):
    ticket_data = {
        "affected_users": affected_users,
        "service_down": service_down,
        "repeated_issue": repeated_issue,
        "waiting_hours": waiting_hours,
        "business_impact": business_impact,
        "vip_customer": vip_customer,
        "previous_tickets": previous_tickets
    }
    
    # 1. Get raw ML prediction and LIME reasons
    result = predict_ticket(ticket_data)
    
    # 2. Challenge 1: Confidence Check
    if result["probability"] < 65.0:
        result["needs_review"] = True
    else:
        result["needs_review"] = False
        
    # 3. Generate the user-friendly explanation using your function
    result["user_friendly_explanation"] = explain_prediction_with_llm(result)
    
    return result

def search_technical_help(query):
    url = "https://api.stackexchange.com/2.3/search/advanced"
    params = {
        "site": "stackoverflow",
        "q": query,
        "sort": "relevance",
        "pagesize": 3
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        results = []
        for item in data.get("items", []):
            results.append({
                "title": item.get("title"),
                "link": item.get("link"),
                "score": item.get("score")
            })
            
        return {
            "success": True,
            "results": results
        }
    except requests.RequestException as e:
        return {
            "success": False,
            "error": str(e)
        }

def assign_support_team(issue_type, priority):
    rules = {
        ("network", "Escalate"): "Senior Network Team",
        ("network", "Normal"): "Network Support",
        ("software", "Escalate"): "Senior Software Team",
        ("software", "Normal"): "Software Support",
        ("account", "Escalate"): "Senior Account Support",
        ("hardware", "Escalate"): "Senior Hardware Team"
    }
    
    key = (issue_type.lower(), priority.capitalize())
    return rules.get(key, "General Support Team")