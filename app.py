from dotenv import load_dotenv

load_dotenv()  # read API keys from a local .env file

from flask import Flask, render_template, request
from agent import run_agent
from tools import assign_support_team

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        action = request.form.get("action")
        
        if action == "analyze":
            user_goal = request.form.get("user_goal")
            if user_goal:
                result = run_agent(user_goal)
                
        elif action == "approve":
            issue_type = request.form.get("issue_type")
            priority = request.form.get("priority")
            # Execute the tool ONLY after human approval
            team = assign_support_team(issue_type, priority)
            result = {
                "final_answer": f"Action Approved. Ticket successfully assigned to the {team}.",
                "steps": [{"tool": "assign_support_team", "arguments": f"issue_type='{issue_type}', priority='{priority}'", "result": team}]
            }
            
        elif action == "cancel":
            result = {
                "final_answer": "Action Cancelled. The ticket assignment was stopped.",
                "steps": []
            }
            
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)