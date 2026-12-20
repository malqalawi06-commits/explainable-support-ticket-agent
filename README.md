# Explainable Support Ticket Agent

An IT support assistant that combines a **machine-learning escalation model** and **LIME explanations** with an **LLM agent**. The agent predicts whether a ticket should be escalated, explains why, and finds related technical help. A person must approve before a ticket is assigned to a team.

> Built during the Agentic AI course at HTU.

## Problem

Support teams have to decide quickly which tickets need escalating. A model can help, but only if people can see *why* it made each decision and stay in control of the final action.

## Key features

- **Escalation classifier**: a scikit-learn `RandomForestClassifier` trained on `support_tickets.csv` (500 synthetic tickets). It uses 7 features: affected users, service down, repeated issue, waiting hours, business impact, VIP customer and previous tickets.
- **Explainability**: `LimeTabularExplainer` returns the top 5 features behind each prediction, and the LLM turns them into a plain-language explanation.
- **Confidence check**: predictions below 65% confidence are flagged `needs_review`. The agent is then told not to assign a team and to recommend a human review instead.
- **Agent with 3 tools**:
  - `predict_support_priority`: the ML model plus LIME
  - `search_technical_help`: searches Stack Exchange
  - `assign_support_team`: rule-based routing, run **only after a person approves**
- **No made-up inputs**: if fields the model needs are missing from the request, the agent asks for them instead of guessing.

## Tech stack

Python · Flask · scikit-learn · LIME · pandas · Groq API (`openai/gpt-oss-20b`) · Stack Exchange API

## How it works

```
Ticket description ──► LLM agent ──► predict_support_priority (RandomForest + LIME)
                                 └─► search_technical_help (Stack Exchange)
                                         │
                       Proposed assignment ──► Approve / Cancel ──► assign_support_team
```

## Project structure

```
explainable-support-ticket-agent/
├── app.py                 # Flask UI: analyze, approve, cancel
├── agent.py               # tool-calling loop (max 5 iterations) and approval gate
├── tools.py               # prediction, Stack Exchange search, team routing
├── ml_model.py            # trains the RandomForest and sets up LIME at startup
├── llm.py                 # Groq client
├── support_tickets.csv    # synthetic training data (500 rows)
├── check_prediction.py    # manual script: one prediction with explanation
├── templates/index.html
├── requirements.txt
└── .env.example
```

## Setup

```bash
git clone https://github.com/<your-username>/explainable-support-ticket-agent.git
cd explainable-support-ticket-agent
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # then add your GROQ_API_KEY
```

## Usage

```bash
python app.py
```

Open <http://127.0.0.1:5000> and describe a ticket, for example:

> The VPN is down for 40 users, it happened before, they have been waiting 6 hours, business impact is 9/10, not a VIP customer, 4 previous tickets.

The model retrains every time the app starts and prints its test accuracy to the console.

## Future improvements

- Save the trained model instead of retraining on every start
- Cross-validation and a proper evaluation report (precision and recall for escalations)
- Test on real, anonymized ticket data
- Unit tests for the tools
