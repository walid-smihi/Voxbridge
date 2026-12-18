"""Identité visuelle : un pont entre deux langues.

L'anglais est en cyan, le français en ambre. L'onde sonore passe de l'un à l'autre.
"""

from PySide6.QtGui import QFontDatabase

from .. import paths

NIGHT = "#12172B"  # fond
PANEL = "#1A2140"  # surfaces
RAISED = "#252D55"  # boutons, champs
LINE = "#343E6E"
LIGHT = "#EEF0F8"  # texte
MIST = "#98A1C4"  # texte secondaire
ENGLISH = "#7CCFE6"
FRENCH = "#FFC266"
RED = "#FF8F80"

DISPLAY = "Bricolage Grotesque"
TEXT = '"Segoe UI Variable Text", "Segoe UI", "Inter"'

# Anciens noms, utilisés par les composants.
INK, PAPER, MUTED, AMBER = NIGHT, LIGHT, MIST, FRENCH


def load_fonts() -> None:
    for font in sorted((paths.asset("fonts")).glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(font))


STYLE = f"""
* {{ font-family: {TEXT}; font-size: 14px; color: {LIGHT}; }}
QMainWindow, QDialog, #root {{ background: {NIGHT}; }}
QLabel {{ background: transparent; }}
QToolTip {{ background: {RAISED}; color: {LIGHT}; border: 1px solid {LINE}; padding: 5px 8px; }}

#header, #footer {{ background: {NIGHT}; }}
#brand {{ font-family: "{DISPLAY}"; font-size: 19px; font-weight: 700; }}
#hero {{ font-family: "{DISPLAY}"; font-size: 34px; font-weight: 700; }}
#title {{ font-family: "{DISPLAY}"; font-size: 28px; font-weight: 700; }}
#section {{ font-family: "{DISPLAY}"; font-size: 17px; font-weight: 600; }}
#muted {{ color: {MIST}; }}
#small {{ color: {MIST}; font-size: 12px; }}
#error {{ color: {RED}; }}
#banner {{ background: #3B2433; border-radius: 12px; color: {RED}; padding: 12px 16px; }}

#english {{ color: {ENGLISH}; font-family: "{DISPLAY}"; font-weight: 600; font-size: 13px;
    background: rgba(124, 207, 230, 26); border-radius: 11px; padding: 4px 12px; }}
#french {{ color: {FRENCH}; font-family: "{DISPLAY}"; font-weight: 600; font-size: 13px;
    background: rgba(255, 194, 102, 26); border-radius: 11px; padding: 4px 12px; }}
#arrow {{ color: {MIST}; font-size: 16px; }}

#stage {{ background: {PANEL}; border-radius: 20px; }}
#liveTag {{ color: {FRENCH}; font-size: 12px; font-weight: 600; }}
#liveText {{ font-family: "{DISPLAY}"; font-size: 27px; font-weight: 500; }}
#liveOriginal {{ color: {ENGLISH}; font-size: 15px; }}
QTextEdit {{
    background: {NIGHT}; border: none; selection-background-color: {FRENCH}; selection-color: {NIGHT}; }}

QPushButton {{ background: {RAISED}; border: 1px solid {RAISED}; border-radius: 10px; padding: 8px 14px; }}
QPushButton:hover {{ border-color: {MIST}; }}
QPushButton:focus {{ border-color: {FRENCH}; }}
QPushButton:disabled {{ color: {MIST}; background: {PANEL}; border-color: {PANEL}; }}
#primary {{ background: {FRENCH}; border: 2px solid {FRENCH}; color: {NIGHT}; border-radius: 19px;
    min-height: 22px;
    font-family: "{DISPLAY}"; font-size: 15px; font-weight: 700; padding: 9px 24px 9px 18px; }}
#primary:hover {{ background: #FFD08A; border-color: #FFD08A; }}
#primary:focus {{ border-color: #FFE0AD; }}
#primary:disabled {{ background: {RAISED}; border-color: {RAISED}; color: {MIST}; }}
#primary[running="true"] {{ background: transparent; color: {FRENCH}; }}
#primary[running="true"]:hover {{ background: rgba(255, 194, 102, 30); }}
#icon {{ background: transparent; border-color: transparent; padding: 7px; border-radius: 10px; }}
#icon:hover {{ background: {PANEL}; }}
#icon:focus {{ border-color: {FRENCH}; }}
#icon:checked {{ background: {RAISED}; }}
#icon:disabled {{ background: transparent; }}
#quiet {{ background: transparent; border-color: transparent; color: {MIST}; border-radius: 15px; }}
#quiet:hover {{ color: {LIGHT}; border-color: {LINE}; }}
#quiet:focus {{ border-color: {FRENCH}; }}
#ghost {{ background: transparent; border-color: {LINE}; border-radius: 15px; padding: 7px 16px 7px 12px; }}
#ghost:hover {{ border-color: {MIST}; background: {PANEL}; }}

#segment {{ background: {PANEL}; border-radius: 19px; }}
#segment QPushButton {{ background: transparent; border: 1px solid transparent; border-radius: 16px;
    padding: 6px 15px; color: {MIST}; }}
#segment QPushButton:checked {{ background: {RAISED}; color: {LIGHT}; }}
#segment QPushButton:hover {{ color: {LIGHT}; }}
#segment QPushButton:focus {{ border-color: {FRENCH}; }}
#segment QPushButton:disabled {{ color: {LINE}; }}
#segment QPushButton:checked:disabled {{ color: {MIST}; }}

#card {{ background: {PANEL}; border-radius: 16px; }}

QComboBox {{ background: {RAISED}; border: 1px solid {RAISED}; border-radius: 10px; padding: 8px 12px; }}
QComboBox:hover {{ border-color: {MIST}; }}
QComboBox:focus {{ border-color: {FRENCH}; }}
QComboBox:disabled {{ color: {MIST}; background: {PANEL}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background: {RAISED}; border: 1px solid {LINE}; selection-background-color: {LINE}; }}

QSlider::groove:horizontal {{ height: 4px; background: {LINE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {FRENCH}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {LIGHT}; width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; }}
QSlider::handle:horizontal:focus {{ background: {FRENCH}; }}

QProgressBar {{ background: {PANEL}; border: none; border-radius: 4px; max-height: 8px; }}
QProgressBar::chunk {{ background: {FRENCH}; border-radius: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent; height: 0; }}
"""
