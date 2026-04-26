"""Entry point — launch the WidebandIQ Analyzer GUI."""

from __future__ import annotations

import sys
from pathlib import Path

from PyQt6 import QtCore, QtGui, QtWidgets

from .gui.main_window import MainWindow
from .gui.settings_dialog import AppSettings


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv

    app = QtWidgets.QApplication(argv)
    app.setApplicationName("WidebandIQ Analyzer")
    app.setOrganizationName("WidebandIQ")

    settings = AppSettings.load()
    win = MainWindow(settings)
    win.show()

    # If a file or folder was passed on the command line, open it.
    for arg in argv[1:]:
        p = Path(arg)
        if p.exists():
            if p.is_dir():
                win.folder_tree.load_folder(p)
            else:
                win.open_path(p)
            break

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
