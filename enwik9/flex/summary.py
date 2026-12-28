"""Report only validated blocks. Excludes executable size and packaging changes."""
from pathlib import Path
import json

root=Path('.experiments/flex')
state=json.loads((root/'comparison/checkpoint.json').read_text())
size=(root/'transfer.zip').stat().st_size
delta=state['trial']-state['stock']
print(f"Verified transformed bytes {state['pos']:,} / 501,032,958")
print(f"Stock {state['stock']:,} B   RAQ {state['trial']:,} B   Delta {delta:+,} B")
print(f"Transfer {size:,} B   Delta including transfer {delta+size:+,} B")
