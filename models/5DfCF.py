"""Compatibility entry point for python models/5DfCF.py."""

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from train import main

    main()
