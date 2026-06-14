"""
A small, safe set of built-in tools that Agents can call via Azure OpenAI
function calling. Kept intentionally minimal/lightweight - no external
services beyond the configured RAG vector store.
"""
import ast
import datetime
import operator as op

from sqlalchemy.orm import Session

from . import azure_client, vector_store

# --- Safe arithmetic evaluator -------------------------------------------------

_ALLOWED_OPERATORS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
    ast.Pow: op.pow, ast.Mod: op.mod, ast.USub: op.neg, ast.UAdd: op.pos,
    ast.FloorDiv: op.floordiv,
}


def _eval_node(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants allowed")
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError("Operator not allowed")
        return _ALLOWED_OPERATORS[op_type](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError("Operator not allowed")
        return _ALLOWED_OPERATORS[op_type](_eval_node(node.operand))
    raise ValueError("Unsupported expression")


def calculator(expression: str) -> str:
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
        return str(result)
    except Exception as e:  # noqa: BLE001
        return f"Error evaluating expression: {e}"


def current_datetime() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def rag_search(db_session: Session, collection_chroma_name: str, query_text: str, top_k: int = 4) -> str:
    embedding = azure_client.embed_texts(db_session, [query_text])[0]
    results = vector_store.query(collection_chroma_name, embedding, top_k=top_k)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    if not docs:
        return "No relevant documents found."

    out = []
    for doc, meta in zip(docs, metas):
        src = meta.get("source", "unknown")
        page = meta.get("page", "?")
        out.append(f"[Source: {src}, page/slide {page}]\n{doc}")
    return "\n\n".join(out)


# --- Tool registry & OpenAI function-calling schemas ----------------------------

TOOL_DEFINITIONS = {
    "calculator": {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a basic arithmetic expression, e.g. '12 * (3 + 4)'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Arithmetic expression to evaluate"}
                },
                "required": ["expression"],
            },
        },
    },
    "current_datetime": {
        "type": "function",
        "function": {
            "name": "current_datetime",
            "description": "Get the current local date and time.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    "rag_search": {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": "Search the configured knowledge base (document collection) for relevant passages.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"}
                },
                "required": ["query"],
            },
        },
    },
}


def get_tool_schemas(tool_names: list[str]) -> list[dict]:
    return [TOOL_DEFINITIONS[name] for name in tool_names if name in TOOL_DEFINITIONS]
