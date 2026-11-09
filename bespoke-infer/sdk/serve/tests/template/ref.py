import json, sys
from jinja2.sandbox import ImmutableSandboxedEnvironment
from jinja2.ext import loopcontrols
def raise_exception(m): raise Exception(m)
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
env.globals["raise_exception"] = raise_exception
t = env.from_string(open(sys.argv[1]).read())
req = json.load(open(sys.argv[2]))
print(t.render(messages=req["messages"], tools=req.get("tools"), add_generation_prompt=True, **req.get("chat_template_kwargs", {})), end="")
