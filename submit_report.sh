#!/bin/bash
TOKEN=$(curl -s -X POST $TENSOR_API_BASE/tensor/login -H 'Content-Type: application/json' -d "{\"username\": \"$TENSOR_AGENT_USER\", \"password\": \"$TENSOR_AGENT_PASS\"}" | jq -r '.token')
echo "Token: $TOKEN"
curl -s -X POST $TENSOR_API_BASE/tensor/reports -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d @/root/tp-agent/work/m31292/artifacts/DEM-PRESSURE-CELL-ISOTROPY/report_payload.json
