"""Starter command-line entry point for the Petronas structural solver."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Petronas Structural Solver")
    parser.add_argument("--gui", action="store_true", help="select GUI mode")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="select headless mode",
    )
    arguments = parser.parse_args()
    if arguments.gui:
        from petronas_solver.gui.editor import run_editor

        raise SystemExit(run_editor())
    print("Petronas Structural Solver")


if __name__ == "__main__":
    main()
