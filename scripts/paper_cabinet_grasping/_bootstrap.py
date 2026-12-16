"""Local paths and cabinet-specific camera launcher settings."""
from pathlib import Path
import sys
import os
REPO = Path(__file__).resolve().parents[2]
for name in ('tacex_tasks','tacex','tacex_assets','tacex_uipc'):
    sys.path.insert(0,str(REPO/'source'/name))

def configure_launcher(args):
    if args.task not in ('TacEx-Paper-Cabinet-VTPConcat-Full-Cuboid-v0',
                         'TacEx-Paper-Cabinet-VTPConcat-Full-Cuboid-v1'):
        raise ValueError('Unknown cabinet task')
    if args.gui and args.headless:
        raise ValueError('--gui and --headless conflict')
    args.headless = not args.gui
    args.enable_cameras = True
    os.environ['HEADLESS'] = str(int(args.headless))
    os.environ['ENABLE_CAMERAS'] = '1'
