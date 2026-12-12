"""Independent-process RSS high-water probe for Hertz pair response (Linux)."""
import json
import resource
import subprocess
import sys
from pathlib import Path


def probe(n, backend):
    import torch
    from tensordem.hertz_pair_implicit import hertz_pair_response

    torch.set_num_threads(1)
    q = torch.zeros((n, 3), dtype=torch.float64)
    q[:, 0] = torch.linspace(.097, .103, n, dtype=q.dtype)
    for _ in range(3):
        hertz_pair_response(q[:32], .1, 1e6, .025, backend=backend)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = hertz_pair_response(q, .1, 1e6, .025, backend=backend)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(pairs=n, backend=backend, baseline_kib=before, peak_kib=after,
                delta_kib=after-before,
                output_bytes=sum(x.numel()*x.element_size() for x in out))


if __name__ == '__main__':
    if len(sys.argv) == 3:
        print(json.dumps(probe(int(sys.argv[1]), sys.argv[2])))
    else:
        rows = []
        for n in (4096, 32768):
            for backend in ('analytic', 'ad'):
                row = json.loads(subprocess.check_output([sys.executable, __file__, str(n), backend], text=True))
                rows.append(row)
                print(row, flush=True)
        Path('c14_memory.json').write_text(json.dumps(rows, indent=2)+'\n')
