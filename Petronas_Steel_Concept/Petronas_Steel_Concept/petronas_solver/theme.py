"""Shared palette and Qt stylesheet for the engineering-console interface."""

from pathlib import Path
from string import Template

from PySide6.QtGui import QFontDatabase


_FONT_FILES = (
    "Inter[opsz,wght].ttf",
    "JetBrainsMono[wght].ttf",
)
_loaded_font_files: set[str] = set()


def load_application_fonts() -> None:
    """Load optional bundled fonts; Qt silently uses QSS fallbacks if absent."""
    font_dir = Path(__file__).with_name("fonts")
    for filename in _FONT_FILES:
        font_path = font_dir / filename
        if not font_path.is_file() or filename in _loaded_font_files:
            continue
        if QFontDatabase.addApplicationFont(str(font_path)) >= 0:
            _loaded_font_files.add(filename)

PALETTE = {
    "background": "#EAF1F8",
    "surface": "#F8FAFC",
    "section": "#E3EAF2",
    "border": "#B8C6D8",
    "silver": "#9AA5B5",
    "muted": "#53677F",
    "navy": "#0A2342",
    "royal": "#1F4E9C",
    "steel": "#3A6FC4",
    "sky": "#7FB2F0",
    "ice": "#DCEBFA",
    "plot_background": "#F8FAFC",
    "plot_surface": "#EAF1F8",
    "plot_grid": "#C7D2E0",
    "plot_primary": "#1F4E9C",
    "plot_secondary": "#3A6FC4",
    "plot_tertiary": "#7FB2F0",
    "grid": "#7F9DBD",
    "background_lower": "#D6E4F2",
    "solved": "#2E9E6B",
    "stale": "#D9A21B",
    "error": "#D64545",
}


THEME_QSS = Template(
    """
QMainWindow, QWidget {
    background: transparent;
    color: $navy;
    font-family: "Inter", "Segoe UI";
    font-size: 9.5pt;
}
QMainWindow {
    background: $surface;
}
QDialog {
    background-color: $surface;
    color: $navy;
}
QLabel {
    color: $navy;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit,
QTableWidget {
    background: $surface;
    color: $navy;
    border: 1px solid $border;
    border-radius: 3px;
    padding: 4px 7px;
    font-family: "Inter", "Segoe UI";
    font-size: 9.5pt;
    selection-background-color: $steel;
    selection-color: $surface;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QPlainTextEdit:focus, QTextEdit:focus, QTableWidget:focus {
    border-color: $sky;
}
QSpinBox, QDoubleSpinBox, QTableWidget, QComboBox#LoadCaseField {
    font-family: "JetBrains Mono", "Consolas";
}
QComboBox QAbstractItemView {
    background: $surface;
    color: $navy;
    selection-background-color: $steel;
    selection-color: $surface;
}
QPushButton {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #FFFFFF, stop:0.65 $section, stop:1 #D5DCE6);
    color: $navy;
    border: 1px solid $border;
    border-radius: 3px;
    padding: 6px 10px;
    font-family: "Inter", "Segoe UI";
    font-size: 9pt;
    font-weight: 600;
}
QPushButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #FFFFFF, stop:1 $ice);
    color: $navy;
    border-color: $steel;
}
QPushButton:pressed {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 $section, stop:1 $border);
    color: $navy;
    border-color: $sky;
}
QPushButton:checked {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 $ice, stop:1 $sky);
    color: $navy;
    border-color: $steel;
}
QPushButton[buttonRole="primary"] {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 $steel, stop:1 $royal);
    color: #FFFFFF;
    border-color: $sky;
}
QPushButton[buttonRole="primary"]:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 $sky, stop:1 $steel);
    color: #FFFFFF;
    border-color: $ice;
}
QPushButton[buttonRole="primary"]:pressed {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 $royal, stop:1 $surface);
    color: #FFFFFF;
    border-color: $sky;
}
QPushButton[buttonRole="view-active"] {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 $ice, stop:1 $sky);
    color: $navy;
    border-color: $steel;
}
QPushButton:disabled {
    color: $silver;
    border-color: $plot_grid;
    background: $surface;
}
QTabBar::tab {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #FFFFFF, stop:1 $section);
    color: $navy;
    border: 1px solid $border;
    padding: 7px 12px;
    font-family: "Inter", "Segoe UI";
    font-size: 9pt;
    font-weight: 600;
    letter-spacing: 0.4px;
}
QTabBar::tab:selected {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 $royal, stop:1 $sky);
    color: #FFFFFF;
    border: 1px solid $royal;
}
QTabWidget::pane {
    background: $plot_background;
    border: 1px solid $border;
}
QHeaderView::section {
    background: $royal;
    color: #FFFFFF;
    border: 1px solid $plot_grid;
    padding: 5px;
    font-weight: 600;
}
QTableWidget {
    alternate-background-color: $section;
    gridline-color: $plot_grid;
}
QTableWidget::item:selected {
    background: $steel;
    color: #FFFFFF;
}
QScrollBar:vertical, QScrollBar:horizontal {
    background: $surface;
    width: 9px;
    height: 9px;
    margin: 0;
}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
    background: $steel;
    border-radius: 3px;
    min-height: 20px;
    min-width: 20px;
}
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {
    background: $sky;
}
QScrollBar::add-line, QScrollBar::sub-line {
    width: 0;
    height: 0;
}
QToolBar {
    background: $surface;
    border: 1px solid $border;
    spacing: 3px;
}
QToolButton {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #FFFFFF, stop:1 $section);
    color: $navy;
    border: 1px solid $border;
    border-radius: 2px;
    padding: 3px;
}
QToolButton:hover {
    background: $ice;
    border-color: $steel;
}
QToolButton:disabled {
    color: $silver;
    background: $section;
    border-color: $border;
}
QToolButton[buttonRole="primary"] {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 $steel, stop:1 $royal);
    color: #FFFFFF;
    border-color: $sky;
}
QToolButton[buttonRole="primary"]:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 $sky, stop:1 $steel);
    color: #FFFFFF;
}
QFrame#CommandRibbon {
    background: $background;
    border: 1px solid $border;
    border-radius: 3px;
}
QFrame#RibbonGroup {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 $surface, stop:1 $section);
    border: 1px solid $border;
    border-radius: 3px;
}
QLabel#RibbonGroupLabel {
    color: $muted;
    border-top: 1px solid $plot_grid;
    font-family: "Inter", "Segoe UI";
    font-size: 7pt;
    font-weight: 600;
    letter-spacing: 0.5px;
}
QMenu {
    background: $surface;
    color: $navy;
    border: 1px solid $border;
}
QMenu::item:selected {
    background: $steel;
    color: #FFFFFF;
}
QSplitter::handle {
    background: $sky;
    margin: 2px;
}
QFrame#SectionCard, QFrame#InfoCard, QFrame#KpiCard {
    background: $section;
    border: 1px solid $border;
    border-radius: 2px;
}
QFrame#KpiCard {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 $section, stop:0.55 $royal, stop:1 $surface);
    border: 1px solid $border;
    border-radius: 2px;
}
QLabel#SectionCardHeader {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 $section, stop:0.8 $royal, stop:1 $surface);
    color: $navy;
    border-bottom: 1px solid $sky;
    padding: 7px 10px;
    margin: 0 -8px 3px -8px;
    font-family: "Inter", "Segoe UI";
    font-size: 10pt;
    font-weight: 600;
    letter-spacing: 0.5px;
}
QLabel#InfoValue {
    color: $navy;
    font-family: "JetBrains Mono", "Consolas";
}
QLabel#DashboardTitle {
    color: #FFFFFF;
    font-family: "Inter", "Segoe UI";
    font-size: 16pt;
    font-weight: 600;
    letter-spacing: 0.6px;
}
QLabel#DashboardSubtitle, QLabel#DashboardMeta, QLabel#DashboardFooter {
    color: $muted;
    font-family: "JetBrains Mono", "Consolas";
    font-size: 8pt;
}
QLabel#DashboardSubtitle {
    color: $ice;
}
QLabel#DashboardMeta {
    border: 1px solid $border;
    background: $surface;
    color: $navy;
    padding: 5px 8px;
}
QLabel#ExplorerHeading {
    color: $navy;
    padding: 4px 2px;
    font-family: "Inter", "Segoe UI";
    font-size: 11pt;
    font-weight: 600;
    letter-spacing: 0.3px;
}
QTreeWidget {
    background: $surface;
    color: $navy;
    border: 1px solid $border;
    border-radius: 3px;
    padding: 3px;
}
QTreeWidget::item {
    padding: 5px 3px;
}
QTreeWidget::item:hover {
    background: $ice;
}
QTreeWidget::item:selected {
    background: $royal;
    color: #FFFFFF;
}
QLabel#StatusSummary {
    color: $navy;
    font-family: "JetBrains Mono", "Consolas";
    font-size: 8pt;
    padding: 2px 6px;
}
QStatusBar {
    background: $section;
    color: $navy;
    border-top: 1px solid $border;
}
QStatusBar::item {
    border: none;
}
QDockWidget {
    color: $navy;
    font-family: "Inter", "Segoe UI";
}
QDockWidget::title {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 $surface, stop:1 $section);
    color: $navy;
    border-bottom: 2px solid $royal;
    padding: 5px 8px;
    font-weight: 600;
}
QLabel#CanvasStatus {
    color: $navy;
    background: $surface;
    border: 1px solid $border;
    padding: 6px;
    font-family: "JetBrains Mono", "Consolas";
    font-size: 9pt;
}
QLabel#CanvasHint {
    color: $muted;
    padding: 2px 6px;
    font-family: "Inter", "Segoe UI";
}
QLabel#KpiLabel {
    color: $navy;
    font-size: 9pt;
    font-weight: 700;
}
QLabel#KpiValue {
    color: $ice;
    font-family: "JetBrains Mono", "Consolas";
    font-size: 19pt;
    font-weight: 700;
}
QLabel#KpiValue[state="solved"] {
    color: $solved;
}
QLabel#KpiValue[state="stale"] {
    color: $stale;
}
QLabel#DashboardFooter {
    color: $muted;
    font-size: 8pt;
}
QCheckBox {
    spacing: 7px;
    color: $navy;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border: 1px solid $border;
    border-radius: 2px;
    background: $surface;
}
QCheckBox::indicator:hover {
    border-color: $sky;
}
QCheckBox::indicator:checked {
    border-color: $sky;
    background: $steel;
}
QComboBox, QSpinBox, QDoubleSpinBox {
    min-height: 20px;
}
QComboBox::drop-down {
    width: 24px;
    border: 0;
    border-left: 1px solid $border;
}
QComboBox::down-arrow {
    image: none;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid $ice;
}
QToolTip {
    background: $surface;
    color: $navy;
    border: 1px solid $steel;
    padding: 5px 7px;
}
QGroupBox {
    border: 1px solid $border;
    border-radius: 2px;
    margin-top: 8px;
    padding: 7px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
    color: $navy;
    font-family: "Inter", "Segoe UI";
    font-size: 10pt;
    font-weight: 600;
    letter-spacing: 0.4px;
}
QProgressBar {
    background: $section;
    border: 1px solid $border;
    border-radius: 2px;
    text-align: center;
    color: $navy;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 $steel, stop:1 $sky);
    border-radius: 2px;
}
QSlider::groove:horizontal {
    height: 4px;
    background: $plot_grid;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 $steel, stop:1 $sky);
    border-radius: 2px;
}
QSlider::add-page:horizontal {
    background: $plot_grid;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 14px;
    margin: -5px 0;
    border: 1px solid $ice;
    border-radius: 7px;
    background: $ice;
}
QWidget#DashboardHeader {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 $royal, stop:1 $steel);
    border: 1px solid $border;
    border-bottom: 1px solid $sky;
}
QLabel#StatusChip {
    background: transparent;
    border: 1px solid $solved;
    border-radius: 2px;
    color: $solved;
    padding: 6px 9px;
    font-family: "JetBrains Mono", "Consolas";
    font-weight: 700;
}
QLabel#StatusChip[state="stale"] {
    border-color: $stale;
    color: $stale;
}
QLabel#StatusChip[state="error"] {
    border-color: $error;
    color: $error;
}
QLabel#AxisGizmo {
    background: $surface;
    border: 1px solid $border;
    border-radius: 2px;
    padding: 6px;
    font-family: "JetBrains Mono", "Consolas";
    color: $navy;
}
QLabel#StaleBanner[state="stale"] {
    background: $surface;
    color: $stale;
    border: 1px solid $stale;
    padding: 6px;
    font-weight: 700;
}
QLabel#StaleBanner[state="current"] {
    background: $surface;
    color: $solved;
    border: 1px solid $solved;
    padding: 6px;
    font-weight: 700;
}
QLabel#StaleBanner[state="error"] {
    background: $surface;
    color: $error;
    border: 1px solid $error;
    padding: 6px;
    font-weight: 700;
}
QScrollArea, QScrollArea > QWidget > QWidget {
    background: transparent;
}
"""
).substitute(PALETTE)
