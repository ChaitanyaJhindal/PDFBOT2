import json, os, tempfile, requests
from simple_pdfbot import upsert_document, query_document

def handler(request):
    if request.method != "POST":
        return {"statusCode": 405, "body": "Method Not Allowed"}
    try:
        try:
            body = request.get_json() or {}
        except Exception:
            # Fallback parse raw body
            raw = request.body.read() if hasattr(request.body, 'read') else request.body or b''
            if isinstance(raw, bytes):
                raw = raw.decode('utf-8', 'ignore')
            body = json.loads(raw) if raw else {}
        pdf_url = body.get("documents") or body.get("pdf_url")
        questions = body.get("questions") or []
        if not pdf_url or not isinstance(questions, list):
            return {"statusCode": 422, "body": "Invalid payload"}
        # Download PDF
        r = requests.get(pdf_url, timeout=60)
        r.raise_for_status()
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(r.content)
            tmp_path = tmp.name
        doc_id = upsert_document(tmp_path)
        answers = []
        for q in questions:
            ans = query_document(doc_id, q)
            answers.append(ans)
        return {"statusCode": 200, "headers": {"Content-Type": "application/json"}, "body": json.dumps({"answers": answers})}
    except Exception as e:
        return {"statusCode": 500, "body": f"Error: {e}"}
