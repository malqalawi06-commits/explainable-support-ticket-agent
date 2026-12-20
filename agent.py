import json
from tools import predict_support_priority, search_technical_help, assign_support_team
from llm import call_llm

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "predict_support_priority",
            "description": "Predicts if a support ticket should be escalated using a machine learning model. Call this ONLY when all required ticket details are provided.",
            "parameters": {
                "type": "object",
                "properties": {
                    "affected_users": {"type": "integer", "description": "Number of users affected"},
                    "service_down": {"type": "integer", "description": "Is the service completely down? 1 for yes, 0 for no"},
                    "repeated_issue": {"type": "integer", "description": "Has this happened before? 1 for yes, 0 for no"},
                    "waiting_hours": {"type": "integer", "description": "Hours since the issue was reported"},
                    "business_impact": {"type": "integer", "description": "Impact scale from 1 to 10"},
                    "vip_customer": {"type": "integer", "description": "Is the customer a VIP? 1 for yes, 0 for no"},
                    "previous_tickets": {"type": "integer", "description": "Number of previous tickets opened by the customer"}
                },
                "required": ["affected_users", "service_down", "repeated_issue", "waiting_hours", "business_impact", "vip_customer", "previous_tickets"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_technical_help",
            "description": "Searches Stack Overflow for technical resources related to an issue.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query, e.g., 'VPN connection problem'"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "assign_support_team",
            "description": "Assigns the correct support team based on the issue type and ML priority.",
            "parameters": {
                "type": "object",
                "properties": {
                    "issue_type": {"type": "string", "description": "Category of issue: 'network', 'software', 'account', or 'hardware'"},
                    "priority": {"type": "string", "description": "Priority level: 'Normal' or 'Escalate'"}
                },
                "required": ["issue_type", "priority"]
            }
        }
    }
]
def execute_tool(tool_name, arguments):
    try:
        # Convert JSON string arguments to a Python dictionary
        if isinstance(arguments, str):
            kwargs = json.loads(arguments)
        else:
            kwargs = arguments

        # Dispatch to the correct function
        if tool_name == "predict_support_priority":
            return predict_support_priority(**kwargs)
        elif tool_name == "search_technical_help":
            return search_technical_help(**kwargs)
        elif tool_name == "assign_support_team":
            return assign_support_team(**kwargs)
        else:
            return {"error": "Unknown tool"}
            
    except Exception as e:
        return {"error": f"Tool execution failed: {str(e)}"}



def run_agent(user_goal, max_iterations=5):
    # Maintain simple state as required
    state = {
        "goal": user_goal,
        "iteration": 0,
        "tools_used": [],
        "steps": [],
        "final_answer": None
    }
    
    # System prompt addresses Task 9 (Groq explanation) and Challenge 2 (Validation)
    messages = [
        {
            "role": "system", 
            "content": (
                "You are an Explainable IT Support Agent. "
                "RULES: "
                "1. ML decides WHAT. LIME explains WHY. Translate LIME technical reasons into simple human language without inventing new evidence. "
                "2. Do NOT invent missing values to satisfy the ML tool. If the user goal is missing required fields (like business_impact, vip_customer, waiting_hours, etc.), ask them for clarification instead of calling the tool. "
                "3. If an API tool returns an error, continue gracefully and inform the user you could not fetch external resources."
                # Add this rule to your system prompt in agent.py:
                "4. If the ML tool returns 'needs_review': True, do NOT assign a team. Tell the user the ML confidence is low and recommend human review."  
            )
        },
        {"role": "user", "content": user_goal}
    ]
    
    while state["iteration"] < max_iterations:
        state["iteration"] += 1
        
        # Send messages + TOOLS to Groq
        response = call_llm(messages, TOOLS)
        message = response.choices[0].message
        messages.append(message)
        
        # If no tools are called, the agent has produced the final answer
        if not message.tool_calls:
            state["final_answer"] = message.content
            break
            
        # Execute requested tools and send observations back
        for tool_call in message.tool_calls:
            tool_name = tool_call.function.name
            arguments = tool_call.function.arguments
            
            # Challenge 4: Intercept Escalation Assignments for Human Approval
            if tool_name == "assign_support_team":
                kwargs = json.loads(arguments) if isinstance(arguments, str) else arguments
                if kwargs.get("priority") == "Escalate":
                    from tools import assign_support_team
                    proposed_team = assign_support_team(**kwargs)
                    
                    state["pending_approval"] = {
                        "team": proposed_team,
                        "kwargs": kwargs
                    }
                    state["final_answer"] = "This ticket requires escalation. Human approval is needed before assigning the team."
                    break # Halt the loop, do not execute the tool 

            result = execute_tool(tool_name, arguments)
            
            # Record execution trace
            state["tools_used"].append(tool_name)
            state["steps"].append({
                "tool": tool_name,
                "arguments": arguments,
                "result": result
            })
            
            # Provide the tool observation back to the LLM
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_name,
                "content": json.dumps(result)
            })
            
    # Safety fallback if max iterations are hit
    if not state["final_answer"]:
        state["final_answer"] = "Error: Agent reached maximum iterations."
        
    return state    
