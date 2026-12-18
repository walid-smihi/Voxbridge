"""Couleurs et feuille de style."""

INK = "#10232B"
PANEL = "#18313B"
RAISED = "#22414D"
LINE = "#2C4E5B"
PAPER = "#F4EFE4"
MUTED = "#9DB4BC"
AMBER = "#F5B65B"
RED = "#FF9A85"

STYLE = f"""
* {{ font-family: "Segoe UI Variable Text", "Segoe UI", "Inter"; font-size: 14px; color: {PAPER}; }}
QMainWindow, #root {{ background: {INK}; }}
QLabel {{ background: transparent; }}
#bar {{ background: {PANEL}; }}
#muted {{ color: {MUTED}; }}
#error {{ color: {RED}; }}
#title {{ font-size: 26px; font-weight: 600; }}
#live {{ background: {PANEL}; border-radius: 14px; }}
#liveText {{ font-size: 24px; font-weight: 500; }}
#liveOriginal {{ color: {MUTED}; font-size: 15px; }}
QTextEdit {{ background: {INK}; border: none; selection-background-color: {AMBER}; selection-color: {INK}; }}

QPushButton {{ background: {RAISED}; border: 1px solid {RAISED}; border-radius: 8px; padding: 8px 14px; }}
QPushButton:hover {{ border-color: {MUTED}; }}
QPushButton:focus {{ border-color: {AMBER}; }}
QPushButton:disabled {{ color: {MUTED}; background: {PANEL}; border-color: {LINE}; }}
QPushButton:checked {{ background: {PAPER}; border-color: {PAPER}; color: {INK}; }}
#primary {{ background: {AMBER}; border-color: {AMBER}; color: {INK}; font-weight: 600; padding: 10px 26px; }}
#primary:hover, #primary:focus {{ border-color: {PAPER}; }}
#primary:disabled {{ background: {RAISED}; border-color: {RAISED}; color: {MUTED}; }}
#quiet {{ background: transparent; border-color: transparent; color: {MUTED}; }}
#quiet:hover {{ color: {PAPER}; border-color: {LINE}; }}
#quiet:focus {{ border-color: {AMBER}; }}

QComboBox {{ background: {RAISED}; border: 1px solid {RAISED}; border-radius: 8px; padding: 8px 12px; }}
QComboBox:hover {{ border-color: {MUTED}; }}
QComboBox:focus {{ border-color: {AMBER}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background: {RAISED}; border: 1px solid {LINE}; selection-background-color: {LINE}; }}

QProgressBar {{ background: {PANEL}; border: none; border-radius: 4px; max-height: 8px; }}
QProgressBar::chunk {{ background: {AMBER}; border-radius: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent; height: 0; }}
QToolTip {{ background: {RAISED}; color: {PAPER}; border: 1px solid {LINE}; padding: 4px; }}
"""
