"""Run `python stock_picker.py` for GUI; --help for a reproducible CLI run."""
import argparse
from pathlib import Path

from core import Config, export_results, load_history, run_pipeline


def launch_gui():
    from gui import launch
    launch()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', help='Run without GUI on this CSV/TSV file')
    p.add_argument('--split', default='2023-01-02')
    p.add_argument('--trees', type=int, default=200)
    p.add_argument('--depth', type=int, default=6, help='0 means unlimited')
    p.add_argument('--picks', type=int, default=5)
    p.add_argument('--cash', default='10000')
    p.add_argument('--out', default='results')
    args = p.parse_args()
    if not args.csv:
        launch_gui()
        return
    try:
        history, notes = load_history(args.csv)
        config = Config(args.split, args.trees, args.depth or None, args.picks, args.cash)
        result = run_pipeline(history, config, notes, print)
        export_results(result, args.out)
        print(result['report'])
        print(f'\nResults written to {Path(args.out).resolve()}')
    except (ValueError, OSError) as exc:
        p.exit(2, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
