# Databricks notebook validation script
# Paste this into a Databricks notebook cell to prove that the model and function calling work
# before deploying the Streamlit App.

import json
from databricks.sdk import WorkspaceClient

MODEL = "databricks-gpt-oss-20b"

orders = {
    "ORD-1001": {"status": "Delivered", "region": "North", "total_amount": 1249.50, "shipment": "Delivered by DHL on 2026-05-05"},
    "ORD-1003": {"status": "Delayed", "region": "West", "total_amount": 899.00, "shipment": "Delayed with DHL"},
    "ORD-1006": {"status": "Remedial Open", "region": "South", "total_amount": 640.25, "shipment": "Exception with DPD"},
}

def get_order_status(order_number: str) -> str:
    order = orders.get(order_number.upper())
    if not order:
        return json.dumps({"error": f"Order {order_number} was not found."})
    return json.dumps({"order_number": order_number.upper(), **order})

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Get the current status and shipment summary for an order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_number": {"type": "string", "description": "Order number, for example ORD-1001."}
                },
                "required": ["order_number"]
            }
        }
    }
]

messages = [
    {"role": "system", "content": "You are a retail order analytics assistant. Use tools for factual order data."},
    {"role": "user", "content": "What is the status of order ORD-1001?"}
]

w = WorkspaceClient()
client = w.serving_endpoints.get_open_ai_client()

response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    tools=tools,
    tool_choice="auto",
    max_tokens=300,
)

msg = response.choices[0].message
print("FIRST RESPONSE CONTENT:", msg.content)
print("TOOL CALLS:")
print(json.dumps([tc.model_dump() for tc in msg.tool_calls] if msg.tool_calls else None, indent=2))

if msg.tool_calls:
    messages.append({
        "role": "assistant",
        "content": msg.content,
        "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
    })

    for tool_call in msg.tool_calls:
        args = json.loads(tool_call.function.arguments)
        output = get_order_status(**args)
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": output,
        })

    final_response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
        max_tokens=300,
    )
    print("\nFINAL ANSWER:")
    print(final_response.choices[0].message.content)
