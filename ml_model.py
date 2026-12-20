import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from lime.lime_tabular import LimeTabularExplainer
df = pd.read_csv("support_tickets.csv")

FEATURES = [
    "affected_users",
    "service_down",
    "repeated_issue",
    "waiting_hours",
    "business_impact",
    "vip_customer",
    "previous_tickets"
]
x=df[FEATURES]
y=df["escalate"]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
model=RandomForestClassifier (random_state=42)
model.fit(x_train, y_train)
predictions = model.predict(x_test)
print("Accuracy:", accuracy_score(y_test, predictions))
explainer = LimeTabularExplainer(x_train.values, feature_names=FEATURES, class_names=["Normal", "Escalate"], mode="classification")
def predict_ticket(ticket):
    customer=pd.DataFrame([ticket], columns=FEATURES)
    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0]
    explanation=explainer.explain_instance(
        customer.iloc[0].values,
        lambda x:model.predict_proba(pd.DataFrame(x,columns=FEATURES)),
        num_features=5
    )
    reasons=explanation.as_list()
    return{
        "prediction": "Escalate" if prediction == 1 else "Normal",
        "probability":round(float(max(probability)) *100,2),
        "reasons": reasons
    }