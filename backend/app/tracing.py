"""Optional LangSmith tracing for the V4 pipeline. OFF by default: nothing is imported or sent unless it is switched on.

Settings (backend/.env or the host's environment):
  LANGSMITH_TRACING=true         switch tracing on (anything else = off)
  LANGSMITH_API_KEY=...          your LangSmith key; without it tracing stays off
  LANGSMITH_PROJECT=researchos   project the traces are filed under
  LANGSMITH_ENDPOINT=...         only for another region, e.g. https://eu.api.smith.langchain.com
  LANGSMITH_HIDE_CONTENT=true    DEFAULT. Sends only step names, timings, token counts, and sizes and counts of inputs and
                                 outputs: no question text, no passages, no claims, no answers. Set to false to send the
                                 full text of every step (for debugging with a team: it includes the questions asked).

Keys and passwords are never part of any traced input. Tracing can never break an answer: any tracing failure is swallowed
and the function runs as if tracing were off.
"""
import contextvars
import functools
import json
import os

_ENV = ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT", "LANGSMITH_WORKSPACE_ID")
_TRUE = ("true", "1", "on", "yes")


def _cfg():
    from . import retrieval_v4 as rv      # imported here: this module must not depend on retrieval at import time
    return rv.cfg()


def enabled(cfg=None):
    """True only when tracing is switched on AND a key is set. Exports the LANGSMITH_* settings (from backend/.env too)
    to the process environment, which is where the langsmith package reads them."""
    try:
        cfg = cfg if cfg is not None else _cfg()
        on = str(cfg.get("LANGSMITH_TRACING") or "").strip().lower() in _TRUE and bool(cfg.get("LANGSMITH_API_KEY"))
        if on:
            for k in _ENV:
                if cfg.get(k):
                    os.environ[k] = str(cfg[k])
            os.environ["LANGSMITH_TRACING"] = "true"
        return on
    except Exception:
        return False


def hide_content(cfg=None):
    """Content is hidden unless LANGSMITH_HIDE_CONTENT is explicitly false."""
    try:
        cfg = cfg if cfg is not None else _cfg()
        return str(cfg.get("LANGSMITH_HIDE_CONTENT") or "true").strip().lower() not in ("false", "0", "off", "no")
    except Exception:
        return True


def shape(value):
    """What a hidden trace shows instead of content: only the kind, the size and the key names."""
    try:
        n = len(json.dumps(value, default=str, ensure_ascii=False))
    except Exception:
        n = -1
    if isinstance(value, dict):
        return {"keys": sorted(str(k) for k in value)[:15], "chars": n}
    if isinstance(value, (list, tuple, set)):
        return {"items": len(value), "chars": n}
    if isinstance(value, str):
        return {"type": "text", "chars": len(value)}
    return {"type": type(value).__name__, "chars": n}


def _hidden_inputs(inputs):
    return {str(k): shape(v) for k, v in (inputs or {}).items() if k not in ("self",)}


def _hidden_outputs(safe_out):
    def f(outputs):
        value = outputs.get("output") if isinstance(outputs, dict) and set(outputs) == {"output"} else outputs
        if safe_out:
            try:
                return safe_out(value)
            except Exception:
                pass
        return shape(value)
    return f


def span(name, run_type="chain", safe_out=None, name_fn=None, tags=None):
    """Decorator: record the call as a LangSmith run when tracing is on, otherwise call the function directly.
    safe_out(result) -> dict gives the few non-content facts a hidden trace keeps (counts, status)."""
    def deco(fn):
        cache = {}

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not enabled():
                return fn(*args, **kwargs)
            try:
                traced = cache.get("t")
                if traced is None:
                    from langsmith import traceable
                    options = dict(name=name, run_type=run_type, tags=list(tags or []) or None)
                    if hide_content():
                        options.update(process_inputs=_hidden_inputs, process_outputs=_hidden_outputs(safe_out))
                    traced = cache["t"] = traceable(**options)(fn)
                extra = {"name": name_fn(args, kwargs)} if name_fn else None
            except Exception:
                return fn(*args, **kwargs)
            return traced(*args, langsmith_extra=extra, **kwargs) if extra else traced(*args, **kwargs)
        return wrapper
    return deco


def in_context(fn):
    """Wrap fn so that, when it runs in another thread, it still belongs to the trace of the thread that created the
    wrapper. Call it in the submitting thread: ex.submit(tracing.in_context(fn), ...)."""
    ctx = contextvars.copy_context()
    return lambda *a, **kw: ctx.run(fn, *a, **kw)


def annotate(**metadata):
    """Attach facts (knowledge base, versions, model) to the run that is currently open. Never sends content."""
    if not enabled():
        return
    try:
        from langsmith.run_helpers import get_current_run_tree
        run = get_current_run_tree()
        if run is not None:
            run.add_metadata({k: v for k, v in metadata.items() if v is not None})
    except Exception:
        pass


def record_usage(model, provider, input_tokens, output_tokens, thinking_tokens=0):
    """Token counts and model name for the model call that is currently open, so LangSmith can total tokens and cost."""
    if not enabled():
        return
    try:
        from langsmith.run_helpers import get_current_run_tree
        run = get_current_run_tree()
        if run is None:
            return
        inp, out = int(input_tokens or 0), int(output_tokens or 0) + int(thinking_tokens or 0)
        run.set(usage_metadata={"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out})
        run.add_metadata({"ls_provider": provider, "ls_model_name": model})
    except Exception:
        pass
