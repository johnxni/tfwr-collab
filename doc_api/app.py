import ast
import os
import sqlite3
from typing import Dict, List, Optional, Tuple

from flask import Flask, Response, abort, jsonify, request

app = Flask(__name__)

SQLITE_URI = os.environ.get("SQLITE_URI", "sqlite:///data/rustpad.db")


def sqlite_path_from_uri(uri: str) -> str:
    if uri.startswith("sqlite:////"):
        return uri[len("sqlite:////") - 1 :]
    if uri.startswith("sqlite:///"):
        return uri[len("sqlite:///") - 1 :]
    if uri.startswith("sqlite:"):
        return uri[len("sqlite:") :]
    return uri


DB_PATH = sqlite_path_from_uri(SQLITE_URI)


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


SHRED_KEY = os.environ.get("SHRED_KEY", "shredme")


OPENAPI = {
    "openapi": "3.0.0",
    "info": {"title": "Rustpad doc API", "version": "0.01"},
    "paths": {
        "/ids": {
            "get": {
                "summary": "Get all document IDs",
                "responses": {"200": {"description": "List of IDs"}},
            }
        },
        "/ids/valid": {
            "get": {
                "summary": "Get valid document IDs",
                "responses": {"200": {"description": "List of valid IDs"}},
            }
        },
        "/documents/all": {
            "get": {
                "summary": "Get all documents",
                "responses": {"200": {"description": "Mapping of id to text"}},
            }
        },
        "/documents/valid": {
            "get": {
                "summary": "Get valid documents (syntax)",
                "responses": {"200": {"description": "Mapping of id to text"}},
            }
        },
        "/documents/invalid": {
            "get": {
                "summary": "Get invalid documents (syntax)",
                "responses": {"200": {"description": "Mapping of id to error"}},
            }
        },
        "/documents": {
            "get": {
                "summary": "Get documents by IDs",
                "parameters": [
                    {
                        "name": "ids",
                        "in": "query",
                        "required": True,
                        "schema": {"type": "string"},
                        "description": "Comma-separated or repeated ids",
                    }
                ],
                "responses": {"200": {"description": "Mapping of id to text"}},
            }
        },
    },
}


# In-memory thread-safe cache of documents snapshot.
# _docs_cache maps id -> text. _cache_lock protects access.
_docs_cache: Dict[str, str] = {}
_cache_lock = __import__("threading").Lock()


def _load_all_documents_from_db() -> Dict[str, str]:
    """Load all documents from the DB and return a mapping id -> text."""
    conn = get_db_connection()
    try:
        cur = conn.execute("SELECT id, text FROM document")
        return {row["id"]: row["text"] for row in cur.fetchall()}
    finally:
        conn.close()


def _load_documents_by_ids(ids: List[str]) -> Dict[str, str]:
    """Load documents for the provided list of ids."""
    if not ids:
        return {}
    placeholders = ",".join(["?"] * len(ids))
    conn = get_db_connection()
    try:
        cur = conn.execute(
            f"SELECT id, text FROM document WHERE id IN ({placeholders})", ids
        )
        return {row["id"]: row["text"] for row in cur.fetchall()}
    finally:
        conn.close()


def _compute_doc_changes(
    old: Dict[str, str], new: Dict[str, str]
) -> Dict[str, Optional[str]]:
    """Compute changed/new/deleted documents between old and new snapshots.

    Return mapping id -> text for changed or new documents. For deleted documents,
    map id -> None.
    """
    changes: Dict[str, Optional[str]] = {}
    # detect new or changed
    for doc_id, text in new.items():
        old_text = old.get(doc_id)
        if old_text is None:
            changes[doc_id] = text
        elif old_text != text:
            changes[doc_id] = text

    # detect deletions
    for doc_id in old.keys():
        if doc_id not in new:
            changes[doc_id] = None

    return changes


@app.route("/openapi.json")
def openapi_json():
    """Return the OpenAPI JSON with a dynamic `servers` entry.

    If the request contains an `X-Forwarded-Prefix` header (set by the proxy)
    we'll use that as the server base so Swagger UI will send requests to
    the correct prefixed paths (e.g. /api/...). Otherwise we fall back to
    Flask's `script_root` or an empty string.
    """
    spec = dict(OPENAPI)
    prefix = request.headers.get("X-Forwarded-Prefix", "")
    # Normalize trailing slash
    if prefix and prefix.endswith("/"):
        prefix = prefix[:-1]

    if not prefix:
        # `script_root` is set when Flask is mounted under a prefix
        prefix = request.script_root or ""

    servers = []
    if prefix:
        servers.append({"url": prefix})
    else:
        # empty string means use the current origin
        servers.append({"url": ""})

    spec["servers"] = servers
    return jsonify(spec)


@app.route("/")
def swagger_ui_root():
    # Serve a tiny Swagger UI that requests the OpenAPI JSON relative to
    # the current path. This ensures that when the app is proxied under
    # /api/ the browser will fetch /api/openapi.json rather than /openapi.json.
    html = """
        <!doctype html>
        <html>
            <head>
                <meta charset="utf-8" />
                <meta name="viewport" content="width=device-width, initial-scale=1">
                <title>Doc API</title>
                <link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist/swagger-ui.css" />
            </head>
            <body>
                <div id="swagger-ui"></div>
                <script src="https://unpkg.com/swagger-ui-dist/swagger-ui-bundle.js"></script>
                <script>
                    window.addEventListener('load', function() {
                        // Build a relative URL to openapi.json so this UI works when
                        // served from a sub-path (e.g. /api/)
                        var base = window.location.pathname;
                        if (!base.endsWith('/')) base = base + '/';
                        var openapiUrl = base + 'openapi.json';

                        const ui = SwaggerUIBundle({
                            url: openapiUrl,
                            dom_id: '#swagger-ui',
                            deepLinking: true,
                            presets: [SwaggerUIBundle.presets.apis],
                        })
                        window.ui = ui
                    })
                </script>
            </body>
        </html>
        """
    return Response(html, mimetype="text/html")


@app.route("/ids", methods=["GET"])
def get_ids():
    conn = get_db_connection()
    try:
        cur = conn.execute("SELECT id FROM document")
        ids = [row[0] for row in cur.fetchall()]
        return jsonify(ids)
    except Exception as e:
        app.logger.exception("Failed to query ids")
        abort(500, description=str(e))
    finally:
        conn.close()


@app.route("/ids/valid", methods=["GET"])
def get_valid_ids():
    """Return a list of IDs whose documents parsed successfully (valid syntax)."""
    valid, _ = _check_syntax_mapping()
    # `valid` is a mapping id -> text; return the keys as a list
    return jsonify(list(valid.keys()))


@app.route("/documents/all", methods=["GET"])
def get_all_documents():
    conn = get_db_connection()
    try:
        cur = conn.execute("SELECT id, text FROM document")
        docs = {row["id"]: row["text"] for row in cur.fetchall()}
        return jsonify(docs)
    except Exception as e:
        app.logger.exception("Failed to query all documents")
        abort(500, description=str(e))
    finally:
        conn.close()


def _check_syntax_mapping() -> Tuple[Dict[str, str], Dict[str, str]]:
    conn = get_db_connection()
    try:
        cur = conn.execute("SELECT id, text FROM document")
        valid: Dict[str, str] = {}
        invalid: Dict[str, str] = {}
        for row in cur.fetchall():
            doc_id = row["id"]
            text = row["text"]
            if len(text) == 0:
                invalid[doc_id] = "Empty document"
                continue

            try:
                ast.parse(text)
                valid[doc_id] = text
            except Exception as e:
                invalid[doc_id] = str(e)
        return valid, invalid
    finally:
        conn.close()


@app.route("/documents/valid", methods=["GET"])
def get_valid_documents():
    valid, _ = _check_syntax_mapping()
    return jsonify(valid)


@app.route("/documents/invalid", methods=["GET"])
def get_invalid_documents():
    _, invalid = _check_syntax_mapping()
    return jsonify(invalid)


@app.route("/documents/cached", methods=["GET"])
def get_documents_cached():
    """Return only documents that changed since last snapshot.

    Response JSON is a mapping id -> text for new/changed docs, and id -> null
    for deleted documents. If there are no changes, return 204 No Content.
    """
    global _docs_cache

    # Parse required ids parameter (repeated or comma-separated)
    raw_ids: List[str] = request.args.getlist("ids")
    if not raw_ids:
        raw = request.args.get("ids", "")
        if raw:
            raw_ids = [raw]

    if not raw_ids:
        abort(400, description="Missing required 'ids' query parameter")

    ids_list: List[str] = []
    for entry in raw_ids:
        ids_list.extend([p.strip() for p in entry.split(",") if p.strip()])

    if len(ids_list) == 0:
        abort(400, description="Missing required 'ids' query parameter")

    # Load only requested documents
    try:
        current_subset = _load_documents_by_ids(ids_list)
    except Exception as e:
        app.logger.exception("Failed to load documents for cached endpoint")
        abort(500, description=str(e))

    # Compute changes only for requested ids and update cache per-id under lock
    changes: Dict[str, Optional[str]] = {}
    with _cache_lock:
        for doc_id in ids_list:
            new_text = current_subset.get(doc_id)
            old_text = _docs_cache.get(doc_id)

            if new_text is None:
                # Document missing (deleted)
                if doc_id in _docs_cache:
                    changes[doc_id] = None
                    # Remove from cache
                    _docs_cache.pop(doc_id, None)
            else:
                # Document exists
                if old_text is None or old_text != new_text:
                    changes[doc_id] = new_text
                # Update cache entry to current
                _docs_cache[doc_id] = new_text

    # Return only the changed mapping (including deletions as null)
    return jsonify(changes)


@app.route("/documents", methods=["GET"])
def get_documents():
    raw_ids: List[str] = request.args.getlist("ids")
    if not raw_ids:
        raw = request.args.get("ids", "")
        if raw:
            raw_ids = [raw]

    if not raw_ids:
        abort(400, description="Missing 'ids' query parameter")

    ids_list: List[str] = []
    for entry in raw_ids:
        ids_list.extend([p.strip() for p in entry.split(",") if p.strip()])

    if len(ids_list) == 0:
        return jsonify({})

    placeholders = ",".join(["?"] * len(ids_list))
    conn = get_db_connection()
    try:
        cur = conn.execute(
            f"SELECT id, text FROM document WHERE id IN ({placeholders})", ids_list
        )
        docs = {row["id"]: row["text"] for row in cur.fetchall()}
        return jsonify(docs)
    except Exception as e:
        app.logger.exception("Failed to query documents")
        abort(500, description=str(e))
    finally:
        conn.close()


@app.route("/shred", methods=["DELETE"])
def shred_documents():
    """Delete documents by IDs.

    This endpoint is intentionally undocumented in the OpenAPI spec.
    """
    # Accept key from query or JSON body
    key = request.args.get("key")
    if not key:
        data = request.get_json(silent=True) or {}
        key = data.get("key")

    if key != SHRED_KEY:
        abort(403, description="Forbidden")

    # Collect ids from query or JSON body (support repeated, comma-separated, or list)
    raw_ids = request.args.getlist("ids")
    if not raw_ids:
        data = request.get_json(silent=True) or {}
        # body may include 'ids' as list or comma-separated string
        body_ids = data.get("ids")
        if isinstance(body_ids, list):
            raw_ids = body_ids
        elif isinstance(body_ids, str):
            raw_ids = [body_ids]

    if not raw_ids:
        abort(400, description="Missing 'ids' parameter")

    ids_list: List[str] = []
    for entry in raw_ids:
        if isinstance(entry, str):
            ids_list.extend([p.strip() for p in entry.split(",") if p.strip()])
        else:
            # Coerce non-string entries
            ids_list.append(str(entry))

    if len(ids_list) == 0:
        return jsonify({"deleted": []})

    placeholders = ",".join(["?"] * len(ids_list))
    conn = get_db_connection()
    try:
        conn.execute(f"DELETE FROM document WHERE id IN ({placeholders})", ids_list)
        conn.commit()
        return jsonify({"deleted": ids_list})
    except Exception as e:
        app.logger.exception("Failed to delete documents")
        abort(500, description=str(e))
    finally:
        conn.close()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3031)
