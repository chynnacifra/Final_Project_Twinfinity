"""Glass styling and icon helpers for the dashboard Explorer."""

from typing import Optional

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsBlurEffect,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsDropShadowEffect,
    QStyle,
    QStyleOptionViewItem,
    QStyledItemDelegate,
    QWidget,
)


# GLASS EXPLORER.
GLASS_EXPLORER_STYLESHEET = """
QWidget#GlassExplorerPanel {
    background: transparent;
    color: #143a85;
    border: 0;
}
QLabel#ExplorerHeading {
    color: #ffffff;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 rgba(15, 50, 150, 224),
        stop:1 rgba(60, 125, 235, 191));
    border: 1px solid rgba(255, 255, 255, 210);
    border-radius: 12px;
    padding: 8px 12px;
    font-family: "Inter", "Segoe UI";
    font-size: 15px;
    font-weight: 700;
}
QTreeWidget#DataEntryTree {
    background: transparent;
    color: #143a85;
    border: 0;
    padding: 2px 0;
    outline: 0;
    font-family: "Inter", "Segoe UI";
    font-size: 12.5px;
}
QTreeWidget#DataEntryTree::item {
    color: #143a85;
    border: 0;
    padding: 4px 5px;
    background: transparent;
}
QTreeWidget#DataEntryTree::item:hover,
QTreeWidget#DataEntryTree::item:selected {
    color: #143a85;
    background: transparent;
}
QTreeWidget#DataEntryTree::branch {
    background: transparent;
}
QScrollBar:vertical {
    width: 6px;
    margin: 2px 0;
    background: transparent;
}
QScrollBar::handle:vertical {
    min-height: 28px;
    border-radius: 3px;
    background: rgba(29, 78, 216, 112);
}
QScrollBar::handle:vertical:hover {
    background: rgba(29, 78, 216, 170);
}
QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical {
    height: 0;
    border: 0;
    background: transparent;
}
QScrollBar::add-page:vertical,
QScrollBar::sub-page:vertical {
    background: transparent;
}
"""


# GLASS PROPERTIES PANEL.
GLASS_PROPERTIES_STYLESHEET = """
QWidget#GlassPropertiesPanel {
    background: transparent;
    color: #143a85;
    border: 0;
}
QWidget#PropertiesContent,
QWidget#ProjectInformationBody,
QWidget#SelectionBody {
    background: transparent;
    border: 0;
}
QScrollArea#PropertiesScrollArea {
    background: transparent;
    border: 0;
}
QScrollArea#PropertiesScrollArea QWidget#qt_scrollarea_viewport {
    background: transparent;
    border: 0;
}
QWidget#GlassPropertiesPanel QLabel {
    background: transparent;
    color: #143a85;
}
QWidget#GlassPropertiesPanel QLabel#DashboardMeta {
    color: #143a85;
    background: rgba(255, 255, 255, 150);
    border: 1px solid rgba(255, 255, 255, 225);
    border-radius: 7px;
    padding: 5px 8px;
    font-weight: 600;
}
QWidget#GlassPropertiesPanel QToolButton {
    color: #0f3aa8;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 rgba(255, 255, 255, 220),
        stop:1 rgba(150, 190, 255, 90));
    border: 1px solid rgba(255, 255, 255, 225);
    border-radius: 10px;
    padding: 5px 8px;
    text-align: left;
    font-weight: 700;
}
QWidget#GlassPropertiesPanel QToolButton:hover,
QWidget#GlassPropertiesPanel QToolButton:checked {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 rgba(255, 255, 255, 245),
        stop:1 rgba(150, 190, 255, 145));
    border-color: rgba(255, 255, 255, 250);
}
QWidget#GlassPropertiesPanel QPushButton {
    color: #143a85;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 rgba(255, 255, 255, 225),
        stop:1 rgba(188, 213, 255, 130));
    border: 1px solid rgba(255, 255, 255, 225);
    border-radius: 8px;
    padding: 5px 7px;
    font-weight: 600;
}
QWidget#GlassPropertiesPanel QPushButton:hover {
    background: rgba(255, 255, 255, 245);
    border-color: #7baaff;
}
QWidget#GlassPropertiesPanel QPushButton:checked {
    background: rgba(150, 190, 255, 125);
    border-color: rgba(255, 255, 255, 245);
}
QWidget#GlassPropertiesPanel QPushButton:disabled {
    color: rgba(20, 58, 133, 115);
    background: rgba(255, 255, 255, 90);
}
QWidget#GlassPropertiesPanel QLineEdit {
    color: #143a85;
    background: rgba(255, 255, 255, 175);
    border: 1px solid rgba(255, 255, 255, 225);
    border-radius: 7px;
    padding: 5px 7px;
    selection-background-color: #4f8cff;
    selection-color: #ffffff;
}
QWidget#GlassPropertiesPanel QLineEdit:focus {
    border-color: #6ea2ff;
    background: rgba(255, 255, 255, 220);
}
"""


# GLASS EXPLORER.
def make_icon_chip(icon_name: str, size: int, variant: str) -> QIcon:
    """Render a high-DPI icon chip with a consistent blue outline glyph."""
    app = QApplication.instance()
    ratio = app.devicePixelRatio() if app is not None else 1.0
    pixmap = QPixmap(max(1, round(size * ratio)), max(1, round(size * ratio)))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    bounds = QRectF(0.5, 0.5, size - 1.0, size - 1.0)
    chip = QPainterPath()
    chip.addRoundedRect(bounds, 7 if variant == "section" else 8, 7 if variant == "section" else 8)

    if variant == "section":
        background = QLinearGradient(bounds.topLeft(), bounds.bottomRight())
        background.setColorAt(0.0, QColor("#4f8cff"))
        background.setColorAt(1.0, QColor("#1d3fc4"))
        glyph_color = QColor("#ffffff")
        border_color = QColor(255, 255, 255, 190)
    else:
        background = QLinearGradient(bounds.topLeft(), bounds.bottomRight())
        background.setColorAt(0.0, QColor("#ffffff"))
        background.setColorAt(1.0, QColor("#bcd5ff"))
        glyph_color = QColor("#1d4ed8")
        border_color = QColor(255, 255, 255, 235)

    painter.fillPath(chip, background)
    painter.setPen(QPen(border_color, 1.0))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(chip)

    if variant != "section":
        painter.setPen(QPen(QColor(20, 58, 133, 34), 1.0))
        painter.drawRoundedRect(bounds.adjusted(1.5, 1.5, -1.5, -1.5), 6, 6)

    painter.save()
    # GLASS EXPLORER.
    painter.translate(size / 2.0, size / 2.0)
    painter.scale(size / 24.0, size / 24.0)
    painter.translate(-12, -12)
    painter.setPen(
        QPen(
            glyph_color,
            1.8,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
    )
    painter.setBrush(Qt.BrushStyle.NoBrush)
    _draw_explorer_glyph(painter, icon_name)
    painter.restore()
    painter.end()
    return QIcon(pixmap)


# GLASS EXPLORER.
def _draw_explorer_glyph(painter: QPainter, icon_name: str) -> None:
    """Paint the small outline glyph used inside Explorer icon chips."""
    if icon_name == "section-profile":
        painter.drawPolygon(
            QPolygonF(
                [
                    QPointF(4, 4),
                    QPointF(20, 4),
                    QPointF(20, 8),
                    QPointF(14, 8),
                    QPointF(14, 16),
                    QPointF(20, 16),
                    QPointF(20, 20),
                    QPointF(4, 20),
                    QPointF(4, 16),
                    QPointF(10, 16),
                    QPointF(10, 8),
                    QPointF(4, 8),
                ]
            )
        )
    elif icon_name == "support-symbol":
        painter.drawLine(12, 4, 5, 17)
        painter.drawLine(12, 4, 19, 17)
        painter.drawLine(5, 17, 19, 17)
        painter.drawLine(4, 20, 20, 20)
        for x in (7, 11, 15, 19):
            painter.drawLine(x, 20, x - 2, 22)
    elif icon_name == "member-beam":
        painter.drawLine(5, 17, 19, 7)
        painter.drawEllipse(QRectF(3, 15, 4, 4))
        painter.drawEllipse(QRectF(17, 5, 4, 4))
    elif icon_name == "load-arrows":
        painter.drawLine(4, 18, 20, 18)
        for x in (7, 12, 17):
            painter.drawLine(x, 4, x, 14)
            painter.drawLine(x - 3, 11, x, 14)
            painter.drawLine(x + 3, 11, x, 14)
    elif icon_name == "view-restore":
        painter.drawRoundedRect(QRectF(3, 3, 17, 12), 1.5, 1.5)
        painter.drawLine(11.5, 15, 11.5, 19)
        painter.drawLine(7, 20, 16, 20)
        painter.drawLine(23, 8, 16, 8)
        painter.drawLine(19, 5, 16, 8)
        painter.drawLine(19, 11, 16, 8)
    elif icon_name == "skybridge":
        painter.drawLine(5, 4, 5, 20)
        painter.drawLine(19, 4, 19, 20)
        painter.drawLine(3, 20, 8, 20)
        painter.drawLine(16, 20, 21, 20)
        painter.drawLine(5, 9, 19, 9)
        painter.drawLine(5, 12, 19, 12)
        painter.drawLine(8, 5, 8, 8)
        painter.drawLine(11, 5, 11, 8)
        painter.drawLine(16, 5, 16, 8)
    elif icon_name == "input-template":
        painter.drawPolyline(
            QPolygonF(
                [
                    QPointF(5, 3),
                    QPointF(15, 3),
                    QPointF(19, 7),
                    QPointF(19, 21),
                    QPointF(5, 21),
                    QPointF(5, 3),
                ]
            )
        )
        painter.drawLine(15, 3, 15, 7)
        painter.drawLine(15, 7, 19, 7)
        painter.drawRect(QRectF(8, 10, 3, 3))
        painter.drawLine(13, 11.5, 17, 11.5)
        painter.drawRect(QRectF(8, 16, 3, 3))
        painter.drawLine(13, 17.5, 17, 17.5)
    elif icon_name == "report-document":
        painter.drawPolyline(
            QPolygonF(
                [
                    QPointF(6, 3),
                    QPointF(15, 3),
                    QPointF(19, 7),
                    QPointF(19, 21),
                    QPointF(6, 21),
                    QPointF(6, 3),
                ]
            )
        )
        painter.drawLine(15, 3, 15, 7)
        painter.drawLine(15, 7, 19, 7)
        painter.drawLine(9, 10, 16, 10)
        painter.drawLine(9, 13, 16, 13)
        painter.drawLine(9, 17, 10, 17)
        painter.drawLine(13, 17, 14, 17)
        painter.drawLine(17, 17, 18, 17)
    elif icon_name == "import-document":
        painter.drawPolyline(
            QPolygonF(
                [
                    QPointF(6, 3),
                    QPointF(15, 3),
                    QPointF(19, 7),
                    QPointF(19, 21),
                    QPointF(6, 21),
                    QPointF(6, 3),
                ]
            )
        )
        painter.drawLine(15, 3, 15, 7)
        painter.drawLine(15, 7, 19, 7)
        painter.drawLine(12, 9, 12, 15)
        painter.drawLine(9, 12, 12, 15)
        painter.drawLine(15, 12, 12, 15)
        painter.drawLine(9, 18, 15, 18)
    elif icon_name == "cube-outline":
        painter.drawPolygon(
            QPolygonF(
                [
                    QPointF(12, 4.5),
                    QPointF(19, 8.2),
                    QPointF(19, 15.8),
                    QPointF(12, 19.5),
                    QPointF(5, 15.8),
                    QPointF(5, 8.2),
                ]
            )
        )
        painter.drawLine(5, 8.2, 12, 12)
        painter.drawLine(19, 8.2, 12, 12)
        painter.drawLine(12, 12, 12, 19.5)
    elif icon_name == "grid":
        for x in (5, 11, 17):
            for y in (5, 11, 17):
                painter.drawRect(QRectF(x, y, 3.5, 3.5))
    elif icon_name == "crosshairs":
        painter.drawEllipse(QRectF(7, 7, 10, 10))
        painter.drawLine(12, 3.5, 12, 7)
        painter.drawLine(12, 17, 12, 20.5)
        painter.drawLine(3.5, 12, 7, 12)
        painter.drawLine(17, 12, 20.5, 12)
    elif icon_name == "triangle-outline":
        painter.drawPolygon(
            QPolygonF([QPointF(12, 4.5), QPointF(20, 18.5), QPointF(4, 18.5)])
        )
    elif icon_name == "vector-line":
        painter.drawLine(5, 18.5, 18, 5.5)
        painter.drawLine(13.5, 5.5, 18, 5.5)
        painter.drawLine(18, 5.5, 18, 10)
        painter.drawEllipse(QRectF(3.5, 17, 3, 3))
    elif icon_name == "view-dashboard-outline":
        painter.drawRoundedRect(QRectF(4.5, 5, 15, 14), 2, 2)
        painter.drawLine(12, 5, 12, 19)
        painter.drawLine(4.5, 11, 12, 11)
        painter.drawLine(12, 14, 19.5, 14)
    elif icon_name == "tune-variant":
        for y, knob_x in ((6, 9), (12, 16), (18, 11)):
            painter.drawLine(4.5, y, 19.5, y)
            painter.drawEllipse(QRectF(knob_x - 1.6, y - 1.6, 3.2, 3.2))
    elif icon_name == "layers-outline":
        for offset in (0, 4, 8):
            painter.drawPolyline(
                QPolygonF(
                    [
                        QPointF(12, 4 + offset),
                        QPointF(19, 8 + offset),
                        QPointF(12, 12 + offset),
                        QPointF(5, 8 + offset),
                    ]
                )
            )
    elif icon_name == "ruler-square":
        painter.drawRoundedRect(QRectF(5, 5, 14, 14), 1.5, 1.5)
        painter.drawLine(7.5, 16.5, 16.5, 7.5)
        for x, y in ((9, 15), (11.5, 12.5), (14, 10)):
            painter.drawLine(x, y, x + 1.5, y + 1.5)
    elif icon_name == "group":
        painter.drawEllipse(QRectF(8.5, 5, 7, 7))
        painter.drawEllipse(QRectF(3.5, 8, 5, 5))
        painter.drawEllipse(QRectF(15.5, 8, 5, 5))
        painter.drawArc(QRectF(5.5, 12, 13, 9), 0, 180 * 16)
        painter.drawArc(QRectF(1.5, 14, 8, 7), 0, 150 * 16)
        painter.drawArc(QRectF(14.5, 14, 8, 7), 30 * 16, 150 * 16)
    elif icon_name in ("arrow-down-bold-outline", "arrow-down"):
        painter.drawLine(12, 4.5, 12, 15)
        painter.drawLine(7.5, 11, 12, 15.5)
        painter.drawLine(16.5, 11, 12, 15.5)
        if icon_name == "arrow-down-bold-outline":
            painter.drawLine(5.5, 19, 18.5, 19)
            painter.drawLine(8, 16.5, 8, 19)
            painter.drawLine(16, 16.5, 16, 19)
    elif icon_name == "arrow-collapse-down":
        painter.drawLine(12, 3.5, 12, 12.5)
        painter.drawLine(8.5, 9, 12, 12.5)
        painter.drawLine(15.5, 9, 12, 12.5)
        painter.drawLine(5, 14.5, 12, 20)
        painter.drawLine(19, 14.5, 12, 20)
    elif icon_name == "plus-circle-outline":
        painter.drawEllipse(QRectF(4.5, 4.5, 15, 15))
        painter.drawLine(12, 8, 12, 16)
        painter.drawLine(8, 12, 16, 12)
    elif icon_name == "cog-outline":
        painter.drawEllipse(QRectF(7, 7, 10, 10))
        painter.drawEllipse(QRectF(10, 10, 4, 4))
        for angle in range(0, 360, 45):
            painter.save()
            painter.translate(12, 12)
            painter.rotate(angle)
            painter.drawLine(0, -6.5, 0, -9)
            painter.restore()
    elif icon_name == "ruler":
        painter.drawRoundedRect(QRectF(4.5, 7, 15, 10), 1.5, 1.5)
        for x, length in ((8, 4), (11, 2.5), (14, 4), (17, 2.5)):
            painter.drawLine(x, 7, x, 7 + length)


# GLASS EXPLORER.
class ExplorerItemDelegate(QStyledItemDelegate):
    """Paint glass pills and selection treatments without changing tree behavior."""

    SECTION_ROLE = int(Qt.ItemDataRole.UserRole) + 1

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        is_section = bool(index.data(self.SECTION_ROLE))
        row = QRectF(option.rect).adjusted(3, 2, -4, -2)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if is_section:
            gradient = QLinearGradient(row.topLeft(), row.bottomRight())
            gradient.setColorAt(0.0, QColor(255, 255, 255, 222))
            gradient.setColorAt(1.0, QColor(150, 190, 255, 90))
            painter.setBrush(gradient)
            painter.setPen(QPen(QColor(255, 255, 255, 232), 1))
            painter.drawRoundedRect(row, 11, 11)
        elif option.state & (
            QStyle.StateFlag.State_MouseOver | QStyle.StateFlag.State_Selected
        ):
            selected = bool(option.state & QStyle.StateFlag.State_Selected)
            gradient = QLinearGradient(row.left(), row.top(), row.right(), row.top())
            gradient.setColorAt(0.0, QColor(255, 255, 255, 190 if selected else 130))
            gradient.setColorAt(1.0, QColor(255, 255, 255, 0))
            painter.setBrush(gradient)
            painter.setPen(
                QPen(QColor(255, 255, 255, 165 if selected else 90), 0.8)
                if selected
                else Qt.PenStyle.NoPen
            )
            painter.drawRoundedRect(row, 9, 9)

        # GLASS EXPLORER.
        icon = QIcon(index.data(Qt.ItemDataRole.DecorationRole))
        icon_size = 22 if is_section else 24
        icon_rect = QRectF(
            option.rect.left() + 8,
            option.rect.center().y() - icon_size / 2,
            icon_size,
            icon_size,
        )
        if not icon.isNull():
            icon.paint(
                painter,
                icon_rect.toRect(),
                Qt.AlignmentFlag.AlignCenter,
                QIcon.Mode.Normal,
            )

        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        font = option.font
        font.setPixelSize(13)
        font.setBold(is_section)
        painter.setFont(font)
        text_color = QColor("#0f3aa8" if is_section else "#143a85")
        if not option.state & QStyle.StateFlag.State_Enabled:
            text_color = QColor("#8294b8")
        painter.setPen(text_color)
        text_rect = QRectF(
            icon_rect.right() + 9,
            option.rect.top(),
            max(0, option.rect.right() - icon_rect.right() - 15),
            option.rect.height(),
        )
        painter.drawText(
            text_rect,
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            text,
        )
        painter.restore()


# GLASS EXPLORER.
class GlassPanel(QWidget):
    """Translucent Explorer container with a throttled, cached backdrop blur."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("GlassExplorerPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAutoFillBackground(False)
        self._backdrop = QPixmap()
        self._capturing_backdrop = False
        self._refresh_queued = False

        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(30)
        shadow.setOffset(0, 10)
        shadow.setColor(QColor(20, 60, 160, 56))
        self.setGraphicsEffect(shadow)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(500)
        self._refresh_timer.timeout.connect(self._refresh_backdrop)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        panel_path = QPainterPath()
        panel_path.addRoundedRect(QRectF(self.rect()), 16, 16)
        painter.setClipPath(panel_path)

        if not self._backdrop.isNull():
            painter.drawPixmap(self.rect(), self._backdrop)

        glow = QLinearGradient(
            QPointF(self.width(), 0), QPointF(0, self.height())
        )
        glow.setColorAt(0.0, QColor(107, 166, 255, 42))
        glow.setColorAt(0.55, QColor(255, 255, 255, 12))
        glow.setColorAt(1.0, QColor(82, 146, 255, 48))
        painter.fillRect(self.rect(), glow)

        glass = QLinearGradient(QPointF(0, 0), QPointF(self.width(), self.height()))
        glass.setColorAt(0.0, QColor(255, 255, 255, 158))
        glass.setColorAt(1.0, QColor(255, 255, 255, 46))
        painter.fillPath(panel_path, glass)
        painter.setClipping(False)

        painter.setPen(QPen(QColor(255, 255, 255, 218), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(panel_path)
        painter.setPen(QPen(QColor(255, 255, 255, 130), 1))
        painter.drawLine(16, 1, max(16, self.width() - 16), 1)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._queue_backdrop_refresh()

    def moveEvent(self, event) -> None:
        super().moveEvent(event)
        self._queue_backdrop_refresh()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._refresh_timer.start()
        self._queue_backdrop_refresh()

    def hideEvent(self, event) -> None:
        self._refresh_timer.stop()
        super().hideEvent(event)

    def _queue_backdrop_refresh(self) -> None:
        if self._refresh_queued:
            return
        self._refresh_queued = True
        QTimer.singleShot(0, self._run_queued_backdrop_refresh)

    def _run_queued_backdrop_refresh(self) -> None:
        self._refresh_queued = False
        self._refresh_backdrop()

    def _refresh_backdrop(self) -> None:
        parent = self.parentWidget()
        if (
            parent is None
            or not self.isVisible()
            or self.width() <= 0
            or self.height() <= 0
            or self._capturing_backdrop
        ):
            return

        self._capturing_backdrop = True
        self.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        try:
            captured = parent.grab(self.geometry())
        finally:
            self.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, False)
            self._capturing_backdrop = False

        if captured.isNull():
            return
        source = captured.toImage()
        source.setDevicePixelRatio(1.0)
        small_size = QSize(max(1, self.width() // 3), max(1, self.height() // 3))
        small = QPixmap.fromImage(
            source.scaled(
                small_size,
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        scene = QGraphicsScene()
        scene.setSceneRect(QRectF(0, 0, small.width(), small.height()))
        item = QGraphicsPixmapItem(small)
        blur = QGraphicsBlurEffect()
        blur.setBlurRadius(8)
        item.setGraphicsEffect(blur)
        scene.addItem(item)
        blurred = QPixmap(small.size())
        blurred.fill(Qt.GlobalColor.transparent)
        painter = QPainter(blurred)
        scene.render(
            painter,
            QRectF(0, 0, small.width(), small.height()),
            scene.sceneRect(),
        )
        painter.end()
        self._backdrop = blurred.scaled(
            self.size(),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.update()
