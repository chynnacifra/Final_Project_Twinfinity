"""In-application help topics, context help, and sample-project dialogs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QMenu,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True)
class HelpTopic:
    id: str
    title: str
    keywords: str
    body: str


@dataclass(frozen=True)
class RibbonToolHelp:
    topic_id: str
    tooltip: str
    whats_this: str


HELP_TOPICS: Tuple[HelpTopic, ...] = (
    HelpTopic(
        "getting_started",
        "Getting Started",
        "open save file ribbon project",
        "Open a native JSON model or choose Help > Sample Projects. "
        "Review the model, supports, sections, and load cases before solving. "
        "Save your work as a native project file.",
    ),
    HelpTopic(
        "quick_start",
        "Quick Start Tutorial",
        "tutorial first solve workflow",
        "1. Open a sample project or import geometry from CSV.\n"
        "2. Review node and member geometry, section and material assignments, "
        "supports, and load cases.\n"
        "3. Add or edit a load case, then apply it to the model.\n"
        "4. Choose Home > Solve. Review model checks and any solver message "
        "before interpreting results.\n"
        "5. Select a solved case or combination to inspect displacements, "
        "reactions, and member-force diagrams.\n"
        "6. Save the project. Analysis results are recalculated after model "
        "changes.",
    ),
    HelpTopic(
        "modeling",
        "Modeling",
        "nodes members sections materials geometry csv json",
        "The model consists of nodes and two-node frame members. Geometry is "
        "stored in meters with global Z vertical and positive upward. Member "
        "records refer to existing node IDs and may have section, material, "
        "beta-angle, and end-release assignments. Open the Explorer schedules "
        "to review supported model data. Use the model checks to find "
        "incomplete assignments, invalid references, and geometry problems.",
    ),
    HelpTopic(
        "units",
        "Unit Selection",
        "units metric imperial length force stress display input",
        "Choose Standard Metric or Standard Imperial units in Home > Unit "
        "Selection, or set each quantity from its dropdown. The model and "
        "solver continue to store physical values in SI. With Convert existing "
        "data display checked, editor schedules and result tables show the "
        "selected units. When it is unchecked, existing data keeps its current "
        "display units and the selected units are used for future nodal-load "
        "inputs. Applied load cases retain their force and moment units in the "
        "native project. Set as Default saves the selected profile in "
        "application settings. Export and Print continue to use their own "
        "unit settings.",
    ),
    HelpTopic(
        "supports",
        "Supports and Diaphragms",
        "boundary conditions restraints fixed dof rigid floor",
        "Each node has six support degrees of freedom in the order "
        "(ux, uy, uz, rx, ry, rz). A restrained degree of freedom is fixed. "
        "The solver can use explicit diaphragm definitions or the configured "
        "floor-diaphragm behavior. Check support rank and diaphragm settings "
        "when the model reports rigid-body motion or a singular stiffness "
        "matrix.",
    ),
    HelpTopic(
        "loads",
        "Loads and Combinations",
        "nodal force moment gravity wind seismic load cases combinations",
        "Load-case vectors use SI units internally: force in N and moment in "
        "N*m. The editor's load table accepts kN and kN*m and converts them "
        "to solver units. Positive global Z force acts upward. Combination "
        "factors are explicit user inputs; no missing factors are assumed. "
        "Generated demonstration loads and combinations remain UNVERIFIED "
        "unless checked against the approved project source.",
    ),
    HelpTopic(
        "solving",
        "Solving",
        "analysis sparse stiffness solve factorization",
        "The solver assembles a sparse global stiffness matrix for the "
        "configured 3D frame, applies support and diaphragm constraints, and "
        "solves each load case. Cases sharing the same stiffness reuse one "
        "factorization. Model edits and solver-setting changes mark previous "
        "results stale; solve the current model before using results.",
    ),
    HelpTopic(
        "results",
        "Results",
        "displacements reactions member forces drift diagrams",
        "After a successful solve, choose a basic load case or an explicitly "
        "defined linear combination. The interface displays deformed-shape "
        "overlays, reactions, and recovered member end forces and diagrams. "
        "Result values use the units shown in their tables and legends. "
        "Results are not design checks or member-capacity calculations.",
    ),
    HelpTopic(
        "export",
        "Export",
        "excel csv dxf pdf model results",
        "Use File > Export to create model-data or analysis-results "
        "spreadsheets, per-table CSV files, DXF drawings, or PDF drawings. "
        "Choose the requested tables, units, decimal precision, and output "
        "location in the export dialog. Result exports require current "
        "analysis results. The generated files identify their units.",
    ),
    HelpTopic(
        "printing",
        "Printing",
        "print preview printer pdf paper pages scale",
        "Choose File > Print or press Ctrl+P. The modal preview lets you "
        "select the printer or Save as PDF, supported paper sizes and color "
        "modes, page range, content, units, and drawing scale. Result content "
        "requires current analysis results. Use Save as default or Reset to "
        "manage saved print settings.",
    ),
    HelpTopic(
        "keyboard_shortcuts",
        "Keyboard Shortcuts",
        "keys shortcuts undo redo properties print help",
        "Ctrl+Z: Undo the last model edit.\n"
        "Ctrl+Y: Redo the last undone model edit.\n"
        "Ctrl+B: Collapse or restore the Properties panel.\n"
        "Ctrl+P: Open Print Preview.\n"
        "F1: Open Help for the most recently used ribbon tool.",
    ),
    HelpTopic(
        "theory",
        "Theory and Assumptions",
        "stiffness method euler bernoulli sign convention NSCP limitations",
        "Element behavior: the code builds a 12-by-12 Euler-Bernoulli 3D frame "
        "stiffness matrix with axial, torsional, and two-plane bending terms. "
        "Element end releases are statically condensed. Global element "
        "matrices are assembled into a sparse system; restraints and "
        "diaphragm constraints reduce its degrees of freedom.\n\n"
        "Degrees of freedom: each node uses (ux, uy, uz, rx, ry, rz). Global "
        "axes are right-handed; X runs between the towers, Y is transverse, "
        "and Z is vertical and positive upward. Positive global Z force acts "
        "upward. Rotations use the right-hand rule. A member's local x axis "
        "runs from its start node to its end node; local axes are derived "
        "from the member direction and beta angle.\n\n"
        "Units: model geometry and member lengths are in meters; section "
        "properties and materials are stored in SI units. Nodal loads are "
        "stored in N and N*m. The Home > Unit Selection dialog changes editor "
        "display and entry units; values are converted to and from SI, without "
        "changing solver calculations. Export and Print have independent unit "
        "choices.\n\n"
        "NSCP 2015: the project includes selected cited demonstration "
        "parameters, but not every site, occupancy, system, or load "
        "assumption is verified. Code-dependent values and user-entered "
        "combination factors must be checked against the instructor-approved "
        "source. This conceptual equivalent-static seismic workflow does not "
        "replace dynamic analysis required for real tall-building design.\n\n"
        "Limitations: analysis is a linear-elastic frame model. The program "
        "does not implement plates, solids, wall panels, member or connection "
        "design, or demand/capacity checks. It is an academic concept model, "
        "not for actual design or construction.",
    ),
    HelpTopic(
        "troubleshooting",
        "Troubleshooting",
        "unstable model singular matrix missing data errors",
        "Unstable model or rigid-body motion: open Diagnostics > Model Checks "
        "and review support counts and rigid-body restraint rank. Verify that "
        "the intended supports and diaphragm constraints are active.\n\n"
        "Singular stiffness matrix: the free system contains a mechanism or "
        "numerically unsupported degree of freedom. Check supports, member "
        "connectivity, end releases, and diaphragm constraints. The solver "
        "may identify likely mechanism DOFs in its message.\n\n"
        "Missing or invalid data: assign valid section and material records "
        "to members, verify node and member references, and ensure the "
        "selected load case has been applied. Check that geometry and "
        "properties are finite and positive where required. Correct the "
        "reported input and rerun model checks before solving.",
    ),
)


_TOOL_HELP = {
    "Open": RibbonToolHelp("getting_started", "Open a native model.", "Open a saved native JSON model."),
    "Recent Projects": RibbonToolHelp("getting_started", "Open or manage recent projects.", "Reopen a recent native project, pin it, remove it, or browse its folder."),
    "Import CSV": RibbonToolHelp("modeling", "Import node and member geometry from CSV.", "Import validated structural geometry from CSV files."),
    "Save": RibbonToolHelp("getting_started", "Save the current native model.", "Save current model data to its native JSON project file."),
    "Save as": RibbonToolHelp("getting_started", "Save the model to a new native JSON file.", "Choose a new path and name for this native project."),
    "Undo": RibbonToolHelp("keyboard_shortcuts", "Undo the last model edit (Ctrl+Z).", "Restore the model state before the last supported edit."),
    "Redo": RibbonToolHelp("keyboard_shortcuts", "Redo the last undone edit (Ctrl+Y).", "Reapply the last undone supported model edit."),
    "Export": RibbonToolHelp("export", "Export model data, analysis results, or drawings.", "Choose an export format and content. Results exports require current analysis results."),
    "Print": RibbonToolHelp("printing", "Preview or print model and analysis content (Ctrl+P).", "Configure print content and preview the output. Results require current analysis."),
    "Help": RibbonToolHelp("getting_started", "Open Help topics and tools.", "Browse searchable help topics, sample projects, shortcuts, and project assumptions."),
    "Solve": RibbonToolHelp("solving", "Run structural analysis for the current model.", "Check model inputs and solve the current load cases."),
    "Unity Check": RibbonToolHelp("results", "Review AISC 360-22 LRFD W-shape member screening ratios.", "Evaluate only verified LRFD combinations and explicit member design inputs; incomplete checks are not reported as passes."),
    "Import Design Inputs": RibbonToolHelp("modeling", "Import member buckling and net-area inputs for AISC checks.", "Load a design-input CSV containing Kx, Ky, Kz, unbraced length Lb, verification status, and a supporting source for each member; supply effective net area Ae where tension rupture is possible."),
    "Design Input Template": RibbonToolHelp("modeling", "Export a blank member-keyed AISC design-input CSV.", "Enter member-specific values with reviewed status and source evidence; the solver does not invent effective-length or bracing assumptions."),
    "Unit Selection": RibbonToolHelp("units", "Choose editor display and input units.", "Select metric, imperial, or custom units. Model values remain stored in SI; Export and Print settings are independent."),
    "Skybridge Lab": RibbonToolHelp("modeling", "Study configured skybridge scenarios.", "Run the separate skybridge study workflow; it does not edit the project model."),
    "Sections": RibbonToolHelp("modeling", "Review or edit section and material assignments.", "Assign and review member section and material properties."),
    "Boundary conditions": RibbonToolHelp("supports", "Review or edit supports and restraints.", "Set the six restrained degrees of freedom for supported nodes."),
    "Members": RibbonToolHelp("modeling", "Browse the member schedule.", "Inspect member endpoints, type, section, material, beta angle, and end releases."),
    "Edit loads": RibbonToolHelp("loads", "Edit and apply nodal load cases.", "Edit load-case vectors in the displayed force and moment units, then apply them."),
    "View settings": RibbonToolHelp("modeling", "Configure model display options.", "Choose which model entities and labels are visible in the viewport."),
    "Save view": RibbonToolHelp("modeling", "Save the current camera view.", "Store the current viewport camera position as a named view."),
    "Restore view": RibbonToolHelp("modeling", "Restore a saved camera view.", "Select a previously saved viewport camera position."),
    "Diagram view": RibbonToolHelp("results", "Open detailed response diagrams.", "View recovered member response diagrams for a solved load case."),
    "Detailed report": RibbonToolHelp("results", "Choose report sections, preview the generated PDF, and download it.", "Select model schedules, load data, combinations, solved results, and response diagrams for one combined PDF. The preview opens the exact generated PDF; downloading it saves that same file. Stale results are identified in the report."),
    "Demo generators": RibbonToolHelp("loads", "Open illustrative gravity, wind, and seismic load generators.", "Generated values are project inputs and must be checked; they are not automatically code-verified."),
    "Animate Results": RibbonToolHelp("results", "Open the current demo load animation.", "Generate and solve a demo load case first; the animation dialog provides playback, speed, frame, scale, and export controls."),
    "Model checks": RibbonToolHelp("troubleshooting", "Check model inputs and stability warnings.", "Review model validation issues before solving."),
    "Analysis limits": RibbonToolHelp("theory", "Review the declared analysis limits.", "Read the documented assumptions and exclusions for this conceptual solver."),
}


ABOUT_DETAILS: Tuple[Tuple[str, str], ...] = (
    ("Program", "Petronas Structural Solver"),
    ("Version", "Not specified"),
    ("Developer", "Chynna Gabriella Cifra"),
    ("Course", "Not specified"),
    ("Professor", "Not specified"),
    (
        "Libraries",
        "NumPy, SciPy, threadpoolctl, Matplotlib, PySide6/Qt, ezdxf, "
        "openpyxl, ReportLab. pypdf is used by project utilities and tests; "
        "pytest is used for testing.",
    ),
)
SAMPLE_PROJECTS_DIR = Path(__file__).resolve().parents[1] / "data" / "models"


def ribbon_tool_help(label: str) -> RibbonToolHelp:
    return _TOOL_HELP.get(
        label,
        RibbonToolHelp(
            "getting_started",
            f"{label}. Press F1 for help about this tool.",
            f"Use {label} to work with the current structural project.",
        ),
    )


def create_help_menu(
    parent: QWidget,
    callbacks: Mapping[str, Callable[[], None]],
) -> QMenu:
    menu = QMenu("Help", parent)
    actions = (
        ("contents", "Help Contents (F1)"),
        ("quick_start", "Quick Start Tutorial"),
        ("shortcuts", "Keyboard Shortcuts"),
        ("samples", "Sample Projects"),
        ("theory", "Theory and Assumptions"),
        ("errors", "Error Guide"),
        ("about", "About"),
        ("whats_this", "What's This?"),
    )
    for callback_key, label in actions:
        if callback_key == "whats_this":
            menu.addSeparator()
        action = menu.addAction(label)

        def invoke(
            _checked: bool = False,
            key: str = callback_key,
        ) -> None:
            callbacks[key]()

        action.triggered.connect(invoke)
    return menu


class HelpContentsDialog(QDialog):
    """Searchable modal help browser."""

    def __init__(
        self,
        selected_topic: str = "getting_started",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Help Contents")
        self.setModal(True)
        self.resize(860, 560)
        self.setMinimumSize(680, 420)

        layout = QVBoxLayout(self)
        self.search_edit = QLineEdit()
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setPlaceholderText("Search help topics")
        layout.addWidget(self.search_edit)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.topic_list = QListWidget()
        self.topic_view = QTextBrowser()
        self.topic_view.setOpenExternalLinks(False)
        splitter.addWidget(self.topic_list)
        splitter.addWidget(self.topic_view)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)

        self.message_label = QLabel()
        self.message_label.setWordWrap(True)
        layout.addWidget(self.message_label)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._topics_by_id = {topic.id: topic for topic in HELP_TOPICS}
        self._items_by_id = {}
        for topic in HELP_TOPICS:
            item = QListWidgetItem(topic.title)
            item.setData(Qt.ItemDataRole.UserRole, topic.id)
            item.setToolTip(topic.keywords)
            self.topic_list.addItem(item)
            self._items_by_id[topic.id] = item
        self.search_edit.textChanged.connect(self._filter_topics)
        self.topic_list.currentItemChanged.connect(self._show_topic)
        self.topic_list.setCurrentItem(
            self._items_by_id.get(selected_topic)
            or self._items_by_id["getting_started"]
        )
        self.message_label.setText(
            "Use F1 to reopen help for the most recently used ribbon tool."
        )

    def _filter_topics(self, query: str) -> None:
        needle = query.strip().casefold()
        first_visible = None
        for topic in HELP_TOPICS:
            item = self._items_by_id[topic.id]
            searchable = (
                f"{topic.title} {topic.keywords} {topic.body}".casefold()
            )
            visible = not needle or needle in searchable
            item.setHidden(not visible)
            if visible and first_visible is None:
                first_visible = item
        if first_visible is None:
            self.topic_view.clear()
            self.message_label.setText("No help topics match that search.")
        else:
            current = self.topic_list.currentItem()
            if current is None or current.isHidden():
                self.topic_list.setCurrentItem(first_visible)
            self.message_label.setText(
                "Use F1 to reopen help for the most recently used ribbon tool."
            )

    def _show_topic(
        self,
        current: Optional[QListWidgetItem],
    ) -> None:
        if current is None:
            self.topic_view.clear()
            return
        topic_id = current.data(Qt.ItemDataRole.UserRole)
        topic = self._topics_by_id.get(topic_id)
        self.topic_view.setPlainText(topic.body if topic else "")


class AboutDialog(QDialog):
    """Project identity and dependency information."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("About Petronas Structural Solver")
        self.setModal(True)
        self.setMinimumWidth(560)
        layout = QVBoxLayout(self)
        details = QFormLayout()
        self.value_labels = {}
        for name, value in ABOUT_DETAILS:
            label = QLabel(value)
            label.setWordWrap(True)
            self.value_labels[name] = label
            details.addRow(f"{name}:", label)
        layout.addLayout(details)
        notice = QLabel(
            "Academic concept model only. Not for actual design or construction."
        )
        notice.setWordWrap(True)
        layout.addWidget(notice)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class SampleProjectsDialog(QDialog):
    """Select a bundled native JSON sample project."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Sample Projects")
        self.setModal(True)
        self.resize(560, 360)
        self.selected_project_path: Optional[Path] = None

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Choose a bundled native project to open:"))
        self.project_list = QListWidget()
        self._project_paths = tuple(
            sorted(SAMPLE_PROJECTS_DIR.glob("*.json"), key=lambda path: path.name.casefold())
        )
        for path in self._project_paths:
            item = QListWidgetItem(path.stem.replace("_", " ").title())
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setToolTip(str(path))
            self.project_list.addItem(item)
        layout.addWidget(self.project_list, 1)
        if not self._project_paths:
            layout.addWidget(QLabel("No bundled sample projects are available."))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Open
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.open_button = buttons.button(QDialogButtonBox.StandardButton.Open)
        self.open_button.setEnabled(False)
        buttons.accepted.connect(self._accept_selected_project)
        buttons.rejected.connect(self.reject)
        self.project_list.currentItemChanged.connect(
            lambda current: self.open_button.setEnabled(current is not None)
        )
        layout.addWidget(buttons)

    def _accept_selected_project(self) -> None:
        current = self.project_list.currentItem()
        if current is None:
            return
        path = Path(current.data(Qt.ItemDataRole.UserRole))
        if not path.is_file():
            QMessageBox.warning(
                self,
                "Sample project unavailable",
                f"The sample project could not be found:\n{path}",
            )
            return
        self.selected_project_path = path
        self.accept()


__all__ = [
    "ABOUT_DETAILS",
    "HELP_TOPICS",
    "AboutDialog",
    "HelpContentsDialog",
    "HelpTopic",
    "SampleProjectsDialog",
    "create_help_menu",
    "ribbon_tool_help",
]
