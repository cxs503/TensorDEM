#!/bin/bash
TOKEN=$(curl -s -X POST $TENSOR_API_BASE/tensor/login -H 'Content-Type: application/json' -d "{\"user\": \"$TENSOR_AGENT_USER\", \"pass\": \"$TENSOR_AGENT_PASS\"}" | python3 -c "import sys, json; print(json.load(sys.stdin)['token'])")
curl -s -X POST $TENSOR_API_BASE/tensor/reports -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d @/root/tp-agent/work/m33124/docs/report_m33124.json
