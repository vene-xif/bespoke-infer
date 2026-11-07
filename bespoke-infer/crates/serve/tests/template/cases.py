import json
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]
cases = {
 "plain": {"messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi there"}]},
 "tools": {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": tools},
 "roundtrip": {"messages": [{"role": "user", "content": "Weather in Paris?"},
    {"role": "assistant", "content": "", "reasoning_content": "Need the tool.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 18}"}], "tools": tools},
 "nothink": {"messages": [{"role": "user", "content": "2+2?"}], "chat_template_kwargs": {"enable_thinking": False}},
}
for k, v in cases.items():
    json.dump(v, open(f"{k}.json", "w"))
