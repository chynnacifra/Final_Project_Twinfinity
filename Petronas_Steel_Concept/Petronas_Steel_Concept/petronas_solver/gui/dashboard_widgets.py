"""Reusable widgets and the centralized dashboard theme for the Qt UI."""

from typing import Optional

# HEADER BANNER.
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from petronas_solver.theme import PALETTE, THEME_QSS
from petronas_solver.version import APP_VERSION


# HEADER BANNER.
class _HeaderLogoTile(QWidget):
    """Paint the Twinfinity twin-tower emblem."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("DashboardLogoTile")
        self.setFixedSize(58, 58)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet("background: transparent; border: none;")
        glow = QGraphicsDropShadowEffect(self)
        glow.setBlurRadius(22)
        glow.setOffset(0, 0)
        glow.setColor(QColor(140, 210, 255, 166))
        self.setGraphicsEffect(glow)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        tile = QPainterPath()
        tile.addRoundedRect(0.5, 0.5, 57, 57, 15, 15)
        background = QLinearGradient(0, 0, 58, 58)
        background.setColorAt(0.0, QColor("#2e73ed"))
        background.setColorAt(0.55, QColor("#1746aa"))
        background.setColorAt(1.0, QColor("#0a205d"))
        painter.fillPath(tile, background)
        painter.setPen(QPen(QColor(151, 208, 255, 150), 1))
        painter.drawPath(tile)

        tower_fill = QLinearGradient(0, 11, 0, 48)
        tower_fill.setColorAt(0.0, QColor("#ffffff"))
        tower_fill.setColorAt(1.0, QColor("#9bc4ff"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(tower_fill)
        for center_x in (18, 40):
            tower = QPainterPath()
            tower.moveTo(center_x - 4, 17)
            tower.lineTo(center_x - 4, 14)
            tower.lineTo(center_x - 2, 11)
            tower.lineTo(center_x - 2, 7)
            tower.lineTo(center_x, 4)
            tower.lineTo(center_x + 2, 7)
            tower.lineTo(center_x + 2, 11)
            tower.lineTo(center_x + 4, 14)
            tower.lineTo(center_x + 4, 17)
            tower.lineTo(center_x + 7, 17)
            tower.lineTo(center_x + 7, 47)
            tower.lineTo(center_x - 7, 47)
            tower.lineTo(center_x - 7, 17)
            tower.closeSubpath()
            painter.fillPath(tower, tower_fill)

            painter.setPen(QPen(QColor(48, 96, 188, 125), 0.8))
            painter.drawLine(center_x - 7, 29, center_x + 7, 40)
            painter.drawLine(center_x + 7, 29, center_x - 7, 40)
            painter.drawLine(center_x - 7, 29, center_x + 7, 29)
            painter.drawLine(center_x - 7, 40, center_x + 7, 40)
            painter.setPen(Qt.PenStyle.NoPen)

        infinity = QPainterPath()
        infinity.moveTo(29, 32)
        infinity.cubicTo(36, 26, 52, 26, 52, 32)
        infinity.cubicTo(52, 38, 36, 38, 29, 32)
        infinity.cubicTo(22, 38, 6, 38, 6, 32)
        infinity.cubicTo(6, 26, 22, 26, 29, 32)
        painter.save()
        painter.translate(29, 32)
        painter.scale(0.9, 0.9)
        painter.translate(-29, -32)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(
            QPen(
                QColor("#10368e"),
                5.8,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawPath(infinity)
        symbol_gradient = QLinearGradient(9, 0, 49, 0)
        symbol_gradient.setColorAt(0.0, QColor("#c6edff"))
        symbol_gradient.setColorAt(0.5, QColor("#ffffff"))
        symbol_gradient.setColorAt(1.0, QColor("#9ce5ff"))
        painter.setPen(
            QPen(
                symbol_gradient,
                4.0,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawPath(infinity)
        painter.restore()

        painter.setPen(
            QPen(
                QColor("#f5fbff"),
                1.8,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
            )
        )
        painter.drawLine(11, 50, 47, 50)
        painter.end()


class _GradientHeaderTitle(QLabel):
    """Render the Twinfinity wordmark in white and ice blue."""

    def __init__(self, text: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("DashboardTitle")
        self.setToolTip("Application and current model name")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self.setStyleSheet(
            "background: transparent; color: transparent;"
            "font-family: 'Inter', 'Segoe UI'; font-size: 25px;"
            "font-weight: 700; letter-spacing: 0.2px;"
        )
        title_font = QFont("Inter")
        title_font.setPixelSize(25)
        title_font.setWeight(QFont.Weight.Bold)
        title_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.2)
        self.setFont(title_font)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        metrics = QFontMetrics(self.font())
        text = metrics.elidedText(
            self.text(),
            Qt.TextElideMode.ElideRight,
            max(0, self.width() - 2),
        )
        baseline = (self.height() - metrics.height()) / 2 + metrics.ascent()
        split_at = min(4, len(text))
        prefix = text[:split_at]
        suffix = text[split_at:]
        painter.setFont(self.font())
        painter.setPen(QColor("#ffffff"))
        painter.drawText(QPointF(0, baseline), prefix)
        painter.setPen(QColor("#79d5ff"))
        painter.drawText(
            QPointF(metrics.horizontalAdvance(prefix), baseline),
            suffix,
        )
        painter.end()


class DashboardHeader(QWidget):
    """PySide6 rendering of the compact engineering banner."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("DashboardHeader")
        self.setFixedHeight(104)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet("background: transparent; border: none;")

        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(28)
        shadow.setOffset(0, 10)
        shadow.setColor(QColor(14, 59, 196, 89))
        self.setGraphicsEffect(shadow)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 19)
        layout.setSpacing(16)
        self.logo_tile = _HeaderLogoTile(self)
        layout.addWidget(self.logo_tile, 0, Qt.AlignmentFlag.AlignVCenter)

        title_block = QWidget(self)
        title_block.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        title_block.setStyleSheet("background: transparent;")
        title_layout = QVBoxLayout(title_block)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(6)
        self.title_label = _GradientHeaderTitle(
            "Twinfinity",
            title_block,
        )
        title_layout.addWidget(self.title_label)

        self.tagline_label = QLabel("Two towers. Infinite solutions.", title_block)
        subtitle_font = QFont("Inter")
        subtitle_font.setPixelSize(13)
        subtitle_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.5)
        self.tagline_label.setFont(subtitle_font)
        self.tagline_label.setStyleSheet(
            "background: transparent; color: #cfe4ff;"
        )
        self.tagline_label.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred
        )
        title_layout.addWidget(self.tagline_label)
        layout.addWidget(title_block, 1, Qt.AlignmentFlag.AlignVCenter)

        context = QWidget(self)
        context.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        context.setStyleSheet("background: transparent;")
        context_layout = QVBoxLayout(context)
        context_layout.setContentsMargins(0, 0, 0, 0)
        context_layout.setSpacing(5)
        context_layout.setAlignment(Qt.AlignmentFlag.AlignRight)

        self.status_label = QLabel("MODEL READY", context)
        self.status_label.setObjectName("DashboardHeaderStatus")
        status_font = QFont("JetBrains Mono")
        status_font.setPixelSize(10)
        status_font.setWeight(QFont.Weight.DemiBold)
        status_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
        self.status_label.setFont(status_font)
        self.status_label.setStyleSheet(
            "background: rgba(255, 255, 255, 28);"
            "color: #ffffff;"
            "border: 1px solid rgba(191, 224, 255, 150);"
            "border-radius: 10px;"
            "padding: 5px 11px;"
        )
        status_row = QHBoxLayout()
        status_row.setSpacing(6)
        status_row.addStretch(1)
        status_row.addWidget(self.status_label)
        self.version_label = QLabel(f"VERSION {APP_VERSION}", context)
        self.version_label.setObjectName("DashboardVersion")
        version_font = QFont("JetBrains Mono")
        version_font.setPixelSize(10)
        version_font.setWeight(QFont.Weight.DemiBold)
        self.version_label.setFont(version_font)
        self.version_label.setStyleSheet(
            "background: rgba(255, 255, 255, 18);"
            "color: #cfe4ff;"
            "border: 1px solid rgba(191, 224, 255, 105);"
            "border-radius: 9px;"
            "padding: 4px 9px;"
        )
        self.version_label.setToolTip(
            "Semantic version: major milestones, minor features, patch fixes."
        )
        status_row.addWidget(self.version_label)
        context_layout.addLayout(status_row)

        self.model_label = QLabel("No model open", context)
        model_font = QFont("Inter")
        model_font.setPixelSize(12)
        model_font.setWeight(QFont.Weight.DemiBold)
        self.model_label.setFont(model_font)
        self.model_label.setStyleSheet(
            "background: transparent;"
            "color: #eef7ff;"
        )
        self.model_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        context_layout.addWidget(
            self.model_label,
            0,
            Qt.AlignmentFlag.AlignRight,
        )
        layout.addWidget(context, 0, Qt.AlignmentFlag.AlignVCenter)

    def set_context(
        self,
        model_name: str,
        state: str,
        node_count: int,
        member_count: int,
    ) -> None:
        """Update the compact project context shown in the header."""
        self.model_label.setText(model_name)
        self.status_label.setText(state.upper())
        self.status_label.setToolTip(
            f"{node_count:,} nodes | {member_count:,} members"
        )

    def paintEvent(self, event) -> None:
        width = self.width()
        height = self.height()
        if width <= 0 or height <= 0:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        clip = QPainterPath()
        radius = 14
        clip.moveTo(radius, 0)
        clip.lineTo(width - radius, 0)
        clip.quadTo(width, 0, width, radius)
        clip.lineTo(width, height - radius)
        clip.quadTo(width, height, width - radius, height)
        clip.lineTo(radius, height)
        clip.quadTo(0, height, 0, height - radius)
        clip.lineTo(0, radius)
        clip.quadTo(0, 0, radius, 0)
        clip.closeSubpath()
        painter.setClipPath(clip)

        background = QLinearGradient(0, 0, width, height * 0.26)
        background.setColorAt(0.0, QColor("#061a5c"))
        background.setColorAt(0.52, QColor("#0e3bc4"))
        background.setColorAt(1.0, QColor("#2f86ff"))
        painter.fillPath(clip, background)

        highlight = QRadialGradient(
            QPointF(width * 0.85, 0),
            max(1.0, width * 0.46),
        )
        highlight.setColorAt(0.0, QColor("#4aa3ff"))
        highlight.setColorAt(1.0, QColor(74, 163, 255, 0))
        painter.fillPath(clip, highlight)
        self._draw_grid(painter, width, height)
        if width >= 640:
            self._draw_skyline(painter, width, height)

        accent = QLinearGradient(0, 0, width, 0)
        accent.setColorAt(0.0, QColor("#7fd4ff"))
        accent.setColorAt(0.5, QColor("#ffffff"))
        accent.setColorAt(1.0, QColor("#7fd4ff"))
        painter.fillRect(0, height - 3, width, 3, accent)
        painter.end()

    @staticmethod
    def _draw_grid(painter: QPainter, width: int, height: int) -> None:
        spacing = 22
        start_x = int(width * 0.20)
        for x in range(start_x, width + 1, spacing):
            alpha = round(15 * min(1.0, max(0.0, (x / width - 0.20) / 0.80)))
            if alpha:
                painter.setPen(QPen(QColor(255, 255, 255, alpha), 1))
                painter.drawLine(x, 0, x, height)
        for y in range(0, height + 1, spacing):
            for x in range(start_x, width, spacing):
                alpha = round(
                    15 * min(1.0, max(0.0, (x / width - 0.20) / 0.80))
                )
                if alpha:
                    painter.setPen(QPen(QColor(255, 255, 255, alpha), 1))
                    painter.drawLine(x, y, min(width, x + spacing), y)

    @staticmethod
    def _draw_skyline(painter: QPainter, width: int, height: int) -> None:
        skyline = (
            ((20, 86), (20, 50), (36, 50), (36, 86)),
            ((52, 86), (52, 34), (57, 10), (62, 34), (62, 86)),
            ((84, 86), (84, 40), (88, 20), (92, 40), (92, 86)),
            ((118, 86), (118, 22), (125, 2), (132, 22), (132, 86)),
            ((152, 86), (152, 46), (168, 46), (168, 86)),
            ((186, 86), (186, 20), (193, 2), (200, 20), (200, 86)),
            ((220, 86), (220, 36), (225, 14), (230, 36), (230, 86)),
            ((254, 86), (254, 30), (258, 12), (262, 30), (262, 86)),
            ((286, 86), (286, 48), (308, 48), (308, 86)),
            ((318, 86), (318, 40), (322, 24), (326, 40), (326, 86)),
        )
        painter.save()
        painter.translate(width - 340, height - 84)
        painter.setOpacity(0.18)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#ffffff"))
        for points in skyline:
            shape = QPainterPath()
            shape.moveTo(*points[0])
            for point in points[1:]:
                shape.lineTo(*point)
            shape.closeSubpath()
            painter.drawPath(shape)
        painter.restore()

class DashboardSurface(QWidget):
    """Blue gradient dashboard background with a subtle engineering grid."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("DashboardSurface")

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        gradient = QLinearGradient(0, 0, 0, self.height())
        gradient.setColorAt(0.0, QColor(PALETTE["surface"]))
        gradient.setColorAt(0.55, QColor(PALETTE["background"]))
        gradient.setColorAt(1.0, QColor(PALETTE["background_lower"]))
        painter.fillRect(self.rect(), gradient)

        minor = QColor(PALETTE["grid"])
        minor.setAlpha(24)
        major = QColor(PALETTE["grid"])
        major.setAlpha(46)
        spacing = 20
        x_offset = self.width() % spacing
        y_offset = self.height() % spacing
        for x in range(x_offset, self.width(), spacing):
            painter.setPen(QPen(major if x % (spacing * 5) == 0 else minor, 1))
            painter.drawLine(x, 0, x, self.height())
        for y in range(y_offset, self.height(), spacing):
            painter.setPen(QPen(major if y % (spacing * 5) == 0 else minor, 1))
            painter.drawLine(0, y, self.width(), y)
        painter.end()


class SectionCard(QFrame):
    """Numbered dashboard card that owns one input or analysis page."""

    def __init__(
        self,
        number: str,
        title: str,
        content: Optional[QWidget] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SectionCard")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.header = QLabel(f"{number}  {title.upper()}")
        self.header.setObjectName("SectionCardHeader")
        self.body_layout = QVBoxLayout(self)
        self.body_layout.setContentsMargins(8, 0, 8, 8)
        self.body_layout.setSpacing(6)
        self.body_layout.addWidget(self.header)
        if content is not None:
            self.body_layout.addWidget(content)


class InfoCard(SectionCard):
    """Compact right-column card with monospace value rows."""

    def __init__(
        self,
        number: str,
        title: str,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(number, title, parent=parent)
        self.setObjectName("InfoCard")

    def add_row(self, label: str, value: str, unit: str = "") -> QLabel:
        row = QHBoxLayout()
        row.setSpacing(6)
        name = QLabel(label.upper())
        name.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        result = QLabel(value)
        result.setObjectName("InfoValue")
        result.setAlignment(Qt.AlignmentFlag.AlignRight)
        if unit:
            result.setText(f"{value}  {unit}")
        row.addWidget(name)
        row.addWidget(result)
        self.body_layout.addLayout(row)
        return result


class StatusChip(QLabel):
    """Header status indicator shared by ready, stale, and solved states."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("StatusChip")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumWidth(132)
        self.set_status("MODEL READY", "ok")

    def set_status(self, text: str, state: str) -> None:
        self.setText(f"●  {text}")
        set_style_state(self, "stale" if state == "warning" else state)


class ToggleButton(QPushButton):
    """Flat dashboard toggle button with consistent checked behavior."""

    def __init__(self, text: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self.setCheckable(True)


def scroll_widget(widget: QWidget) -> QScrollArea:
    """Put a dashboard column inside a compact scroll area."""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidget(widget)
    return scroll


def set_style_state(widget: QWidget, state: str) -> None:
    """Set a QSS dynamic property and refresh the widget's style."""
    widget.setProperty("state", state)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
