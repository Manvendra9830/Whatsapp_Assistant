"""Quick test of reply scenarios."""
import time
import urllib.request, json

RUN_ID = int(time.time())


def safe(text):
    return str(text).encode("ascii", errors="replace").decode("ascii")

def post(path, body):
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        "http://localhost:8080" + path, data=data,
        headers={"Content-Type": "application/json"}
    )
    resp = urllib.request.urlopen(req)
    return json.loads(resp.read().decode())

# Test 1: Auto-reply detection
print("=== AUTO-REPLY TEST ===")
for i in range(1, 5):
    r = post("/v1/reply", {
        "conversation_id": f"conv_auto_test_{RUN_ID}",
        "merchant_id": "m_001_drmeera_dentist_delhi",
        "from_role": "merchant",
        "message": "Thank you for contacting Dr. Meera Dental Clinic! Our team will respond shortly.",
        "received_at": "2026-04-26T10:42:00Z",
        "turn_number": i + 1,
    })
    action = r.get("action", "?")
    body = r.get("body", "")[:60]
    print(safe(f"  Turn {i}: action={action} | body={body}"))

# Test 2: Hostile detection
print()
print("=== HOSTILE TEST ===")
r = post("/v1/reply", {
    "conversation_id": f"conv_hostile_test_{RUN_ID}",
    "merchant_id": "m_001_drmeera_dentist_delhi",
    "from_role": "merchant",
    "message": "Stop messaging me. This is useless spam.",
    "received_at": "2026-04-26T10:42:00Z",
    "turn_number": 2,
})
print(safe(f"  action={r.get('action')} | rationale={r.get('rationale', '')[:80]}"))

# Test 3: Intent commitment  
print()
print("=== INTENT TRANSITION TEST ===")
r = post("/v1/reply", {
    "conversation_id": f"conv_intent_test_{RUN_ID}",
    "merchant_id": "m_001_drmeera_dentist_delhi",
    "from_role": "merchant",
    "message": "Ok lets do it. Whats next?",
    "received_at": "2026-04-26T10:42:00Z",
    "turn_number": 2,
})
print(safe(f"  action={r.get('action')} | body={r.get('body', '')[:80]}"))
print(safe(f"  rationale={r.get('rationale', '')[:80]}"))
