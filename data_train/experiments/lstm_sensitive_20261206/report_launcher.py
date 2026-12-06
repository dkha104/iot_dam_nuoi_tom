"""Explicit UTF-8 loading for the long Vietnamese report source on this runtime.
Outputs remain exclusive: only use in a fresh result destination before report creation.
"""
from pathlib import Path
import sys
path=Path(__file__).resolve().with_name('report_sensitive.py')
sys.path.insert(0,str(path.parent))
exec(compile(path.read_text(encoding='utf-8'),str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
