"""Couleurs et feuille de style."""

INK = "#0F1F26"
PANEL = "#162B34"
RAISED = "#1F3A45"
LINE = "#2A4955"
PAPER = "#F4EFE4"
MUTED = "#93ABB4"
AMBER = "#F5B65B"
RED = "#FF9A85"

STYLE = f"""
* {{ font-family: "Segoe UI Variable Text", "Segoe UI", "Inter"; font-size: 14px; color: {PAPER}; }}
QMainWindow, QDialog, #root {{ background: {INK}; }}
QLabel {{ background: transparent; }}
QToolTip {{ background: {RAISED}; color: {PAPER}; border: 1px solid {LINE}; padding: 5px 8px; }}

#header, #footer {{ background: {INK}; }}
#footer {{ border-top: 1px solid {PANEL}; }}
#brand {{ font-size: 17px; font-weight: 600; }}
#muted {{ color: {MUTED}; }}
#small {{ color: {MUTED}; font-size: 12px; }}
#title {{ font-size: 26px; font-weight: 600; }}
#emptyTitle {{ font-size: 20px; font-weight: 600; }}
#section {{ color: {AMBER}; font-size: 12px; font-weight: 600; letter-spacing: 1px; }}
#error {{ color: {RED}; }}
#banner {{ background: #3A2A2A; border-radius: 10px; color: {RED}; padding: 10px 14px; }}

#pill {{ background: {PANEL}; border-radius: 15px; }}
#pill QLabel {{ color: {MUTED}; font-size: 13px; }}

#live {{ background: {PANEL}; border-radius: 14px; border-left: 3px solid {AMBER}; }}
#liveTag {{ color: {AMBER}; font-size: 11px; font-weight: 700; letter-spacing: 1px; }}
#liveText {{ font-size: 24px; font-weight: 500; }}
#liveOriginal {{ color: {MUTED}; font-size: 15px; }}
QTextEdit {{ background: {INK}; border: none; selection-background-color: {AMBER}; selection-color: {INK}; }}

QPushButton {{ background: {RAISED}; border: 1px solid {RAISED}; border-radius: 9px; padding: 8px 14px; }}
QPushButton:hover {{ border-color: {MUTED}; }}
QPushButton:focus {{ border-color: {AMBER}; }}
QPushButton:disabled {{ color: {MUTED}; background: {PANEL}; border-color: {PANEL}; }}
#primary {{ background: {AMBER}; border-color: {AMBER}; color: {INK}; font-weight: 600; padding: 10px 22px; }}
#primary:hover, #primary:focus {{ border-color: {PAPER}; }}
#primary:disabled {{ background: {RAISED}; border-color: {RAISED}; color: {MUTED}; }}
#icon {{ background: transparent; border-color: transparent; padding: 7px; border-radius: 9px; }}
#icon:hover {{ background: {PANEL}; }}
#icon:focus {{ border-color: {AMBER}; }}
#icon:checked {{ background: {RAISED}; }}
#icon:disabled {{ background: transparent; }}
#ghost {{ background: transparent; border-color: {LINE}; }}
#ghost:hover {{ border-color: {MUTED}; }}

#segment {{ background: {PANEL}; border-radius: 10px; }}
#segment QPushButton {{ background: transparent; border: 1px solid transparent; border-radius: 8px;
    padding: 6px 14px; color: {MUTED}; }}
#segment QPushButton:checked {{ background: {RAISED}; color: {PAPER}; }}
#segment QPushButton:hover {{ color: {PAPER}; }}
#segment QPushButton:focus {{ border-color: {AMBER}; }}
#segment QPushButton:disabled {{ color: {LINE}; }}
#segment QPushButton:checked:disabled {{ color: {MUTED}; }}

#card {{ background: {PANEL}; border-radius: 12px; }}

QComboBox {{ background: {RAISED}; border: 1px solid {RAISED}; border-radius: 9px; padding: 8px 12px; }}
QComboBox:hover {{ border-color: {MUTED}; }}
QComboBox:focus {{ border-color: {AMBER}; }}
QComboBox:disabled {{ color: {MUTED}; background: {PANEL}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background: {RAISED}; border: 1px solid {LINE}; selection-background-color: {LINE}; }}

QSlider::groove:horizontal {{ height: 4px; background: {LINE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {AMBER}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {PAPER}; width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; }}
QSlider::handle:horizontal:focus {{ background: {AMBER}; }}
QSlider:disabled {{ opacity: 0.4; }}

QProgressBar {{ background: {PANEL}; border: none; border-radius: 4px; max-height: 8px; }}
QProgressBar::chunk {{ background: {AMBER}; border-radius: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent; height: 0; }}
"""
