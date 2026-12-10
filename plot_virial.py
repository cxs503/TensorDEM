import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import json
import base64
import io

# Load results
with open('artifacts/DEM-VIRIAL-PRESSURE-IDENTITY/results.json', 'r') as f:
    data = json.load(f)

series = data['series']
steps = np.array(series['steps'])
full_virial_rel = np.array(series['full_virial_rel'])

plt.figure(figsize=(10, 6))
plt.plot(steps, full_virial_rel * 100, label='Full Virial Balance |C+W+G|/scale (%)', color='blue')
plt.axhline(y=5.0, color='r', linestyle='--', label='Tolerance (5%)')
plt.xlabel('Step')
plt.ylabel('Relative Error (%)')
plt.title('DEM-VIRIAL-PRESSURE-IDENTITY: Full Virial Balance Convergence')
plt.legend()
plt.grid(True)

# Save to buffer
buf = io.BytesIO()
plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
buf.seek(0)
img_base64 = base64.b64encode(buf.read()).decode('utf-8')

# Save the base64 string to a file for the report
with open('plot_data.json', 'w') as f:
    json.dump({"img_base64": img_base64}, f)

print("Plot saved.")
