"""Single source of scene dimensions; edit environment.json, units are meters."""
import json
from pathlib import Path
ENV = json.loads(Path(__file__).with_name('environment.json').read_text())
