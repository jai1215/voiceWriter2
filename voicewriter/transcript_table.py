"""대화 기록 표 위젯 (PySide6) — 스마트 스크롤, 전문 보기, 다중 행 Ctrl+C 복사 (명세서 10.1)."""

from __future__ import annotations

from html import escape
from typing import Any

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAbstractTextDocumentLayout, QColor, QFont, QKeySequence, QPalette, QTextDocument
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from voicewriter.config import TABLE_FONT_SIZE_PT, TABLE_MIN_ROW_HEIGHT_PX
from voicewriter.storage import format_timestamp, resolve_speaker_display

ROLE_STABLE_LEN = int(Qt.ItemDataRole.UserRole) + 10
ROLE_PROVISIONAL = int(Qt.ItemDataRole.UserRole) + 11


class PartialItalicTextDelegate(QStyledItemDelegate):
    """한 행(셀) 안에서도 확정된 앞부분은 일반 정체, 미확정 뒷부분은 italic 체로 렌더링한다."""

    def _build_document(self, option: QStyleOptionViewItem, index) -> QTextDocument:
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        is_prov = bool(index.data(ROLE_PROVISIONAL))
        stable_len = index.data(ROLE_STABLE_LEN)

        doc = QTextDocument()
        doc.setDefaultFont(option.font)
        doc.setDocumentMargin(4)

        if is_prov:
            split_at = max(0, min(len(text), int(stable_len or 0)))
            stable_part = escape(text[:split_at])
            unstable_part = escape(text[split_at:])
            html = (
                f'<span style="color:#e6edf3; font-style:normal;">{stable_part}</span>'
                f'<span style="color:#8e9aaf; font-style:italic;">{unstable_part}</span>'
            )
        else:
            html = f'<span style="color:#e6edf3; font-style:normal;">{escape(text)}</span>'

        doc.setHtml(html)
        text_width = max(80, option.rect.width() - 8)
        doc.setTextWidth(text_width)
        return doc

    def paint(self, painter, option: QStyleOptionViewItem, index) -> None:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        style = opt.widget.style() if opt.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)

        doc = self._build_document(opt, index)
        painter.save()
        # 세로 중앙 정렬
        doc_h = doc.size().height()
        y_off = opt.rect.top() + max(0.0, (opt.rect.height() - doc_h) / 2.0)
        painter.translate(opt.rect.left() + 4, y_off)
        ctx = QAbstractTextDocumentLayout.PaintContext()
        doc.documentLayout().draw(painter, ctx)
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        if opt.widget is not None:
            col_w = opt.widget.columnWidth(index.column())
            if col_w > 0:
                opt.rect.setWidth(col_w)
        doc = self._build_document(opt, index)
        h = max(TABLE_MIN_ROW_HEIGHT_PX, int(doc.size().height()) + 8)
        return QSize(int(doc.idealWidth()) + 8, h)


class SegmentDetailDialog(QDialog):
    """긴 문장 행 더블 클릭 또는 Enter 시 전문을 보여 주는 다이얼로그 (명세서 10.1)."""

    def __init__(self, seg: dict[str, Any], speaker_display: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("발화 전문 보기")
        self.resize(640, 380)

        layout = QVBoxLayout(self)
        start_s = format_timestamp(seg.get("start", 0.0))
        end_s = format_timestamp(seg.get("end", 0.0))
        header = QLabel(f"<b>{speaker_display}</b> &nbsp; ({start_s} - {end_s})")
        layout.addWidget(header)

        text_box = QPlainTextEdit()
        text_box.setReadOnly(True)
        font = QFont()
        font.setPointSize(TABLE_FONT_SIZE_PT)
        text_box.setFont(font)

        body = str(seg.get("text", "")).strip()
        translation = str(seg.get("translation", "")).strip()
        if translation:
            body += f"\n\n[한국어 번역]\n{translation}"
        text_box.setPlainText(body)
        layout.addWidget(text_box)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


class TranscriptTableWidget(QTableWidget):
    """시간 | 화자 | 텍스트 | (선택) 한국어 대화 기록 표."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._segments: list[dict[str, Any]] = []
        self._speaker_names: dict[str, str] = {}
        self._show_translation = False

        font = QFont()
        font.setPointSize(TABLE_FONT_SIZE_PT)
        self.setFont(font)

        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setAlternatingRowColors(True)
        self.setWordWrap(True)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(TABLE_MIN_ROW_HEIGHT_PX)
        self.verticalHeader().setMinimumSectionSize(TABLE_MIN_ROW_HEIGHT_PX)

        self._text_delegate = PartialItalicTextDelegate(self)
        self._configure_columns(show_translation=False)
        self.cellDoubleClicked.connect(self._on_row_activated)

    def _configure_columns(self, show_translation: bool) -> None:
        self._show_translation = show_translation
        if show_translation:
            self.setColumnCount(3)
            self.setHorizontalHeaderLabels(["시간", "텍스트", "한국어"])
        else:
            self.setColumnCount(2)
            self.setHorizontalHeaderLabels(["시간", "텍스트"])

        self.setItemDelegateForColumn(1, self._text_delegate)

        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        self.setColumnWidth(0, 76)
        if show_translation:
            self.setColumnWidth(1, 440)

    def is_at_bottom(self) -> bool:
        sb = self.verticalScrollBar()
        if sb.maximum() <= 0:
            return True
        return sb.value() >= sb.maximum() - 2

    def set_transcript(
        self,
        segments: list[dict[str, Any]],
        speaker_names: dict[str, str] | None = None,
        *,
        show_translation: bool | None = None,
    ) -> None:
        """대화 기록을 표에 반영한다. 맨 아래를 보고 있을 때만 자동 스크롤한다 (명세서 6장)."""
        was_at_bottom = self.is_at_bottom()
        prev_scroll = self.verticalScrollBar().value()

        self._segments = [dict(s) for s in segments]
        self._speaker_names = dict(speaker_names or {})

        has_any_trans = any(bool(str(s.get("translation", "")).strip()) for s in self._segments)
        want_trans = bool(show_translation) or has_any_trans
        if want_trans != self._show_translation:
            self._configure_columns(want_trans)

        self.setUpdatesEnabled(False)
        try:
            self.setRowCount(len(self._segments))
            for row, seg in enumerate(self._segments):
                time_str = format_timestamp(seg.get("start", 0.0))
                text_str = str(seg.get("text", "")).strip()
                trans_str = str(seg.get("translation", "")).strip()
                is_provisional = bool(seg.get("provisional", False))

                stable_len = seg.get("stable_len", 0) if is_provisional else len(text_str)

                items = [
                    QTableWidgetItem(time_str),
                    QTableWidgetItem(text_str),
                ]
                if self._show_translation:
                    items.append(QTableWidgetItem(trans_str))

                for col, item in enumerate(items):
                    if col == 0:
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    else:
                        item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                    if col == 1:
                        item.setData(ROLE_PROVISIONAL, is_provisional)
                        item.setData(ROLE_STABLE_LEN, int(stable_len))
                    elif is_provisional:
                        f = item.font()
                        f.setItalic(True)
                        item.setFont(f)
                        item.setForeground(QColor("#8e9aaf"))
                    self.setItem(row, col, item)

                self.resizeRowToContents(row)
                if self.rowHeight(row) < TABLE_MIN_ROW_HEIGHT_PX:
                    self.setRowHeight(row, TABLE_MIN_ROW_HEIGHT_PX)
        finally:
            self.setUpdatesEnabled(True)

        if was_at_bottom and self.rowCount() > 0:
            self.scrollToBottom()
        else:
            self.verticalScrollBar().setValue(min(prev_scroll, self.verticalScrollBar().maximum()))

    def clear_transcript(self, *, show_translation: bool = False) -> None:
        self._segments = []
        self._speaker_names = {}
        self.setRowCount(0)
        if show_translation != self._show_translation:
            self._configure_columns(show_translation)

    def _on_row_activated(self, row: int, _col: int = 0) -> None:
        if 0 <= row < len(self._segments):
            seg = self._segments[row]
            spk = resolve_speaker_display(
                str(seg.get("speaker", "")),
                self._speaker_names,
                str(seg.get("source", "")),
            )
            dlg = SegmentDetailDialog(seg, spk, self)
            dlg.exec()

    def copy_selected_rows(self) -> str:
        """선택된 행들의 시간·화자·원문·번역을 탭 구분 텍스트로 클립보드에 복사한다 (명세서 10.1)."""
        selected_rows = sorted({idx.row() for idx in self.selectedIndexes()})
        if not selected_rows:
            return ""
        lines: list[str] = []
        for row in selected_rows:
            cols: list[str] = []
            for col in range(self.columnCount()):
                item = self.item(row, col)
                cols.append(item.text() if item is not None else "")
            lines.append("\t".join(cols))
        text = "\n".join(lines)
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        return text

    def keyPressEvent(self, event) -> None:
        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy_selected_rows()
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            row = self.currentRow()
            if row >= 0:
                self._on_row_activated(row, 0)
                event.accept()
                return
        super().keyPressEvent(event)
