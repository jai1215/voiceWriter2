"""대화 기록 표 위젯 (PySide6) — 스마트 스크롤, 전문 보기, 다중 행 Ctrl+C 복사 (명세서 10.1)."""

from __future__ import annotations

from html import escape
from math import ceil
from typing import Any

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAbstractTextDocumentLayout, QColor, QFont, QKeySequence, QTextDocument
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
ROLE_TRANSLATION = int(Qt.ItemDataRole.UserRole) + 12


class PartialItalicTextDelegate(QStyledItemDelegate):
    """한 행(셀) 안에서도 확정된 앞부분은 일반 정체, 미확정 뒷부분은 italic 체로 렌더링한다."""

    def _build_document(self, option: QStyleOptionViewItem, index) -> QTextDocument:
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        is_prov = bool(index.data(ROLE_PROVISIONAL))
        stable_len = index.data(ROLE_STABLE_LEN)

        table = self.parent()
        translation = index.data(ROLE_TRANSLATION) or ""
        latest = index.row() == table.rowCount() - 1
        primary = table.caption_size if latest else max(13, table.caption_size - 4)
        original = max(12, table.caption_size - 6) if translation else primary

        doc = QTextDocument()
        doc.setDefaultFont(option.font)
        doc.setDocumentMargin(2)
        html = ""
        if translation:
            html = f'<span style="font-size:{primary}px;color:#e6edf3;">{escape(translation)}</span>'
            if latest:
                html = f"<b>{html}</b>"
        if not translation or table.show_original:
            if translation:
                html += "<br>"
            split = max(0, min(len(text), int(stable_len or 0))) if is_prov else len(text)
            color = "#a9b9ce" if translation else "#e6edf3"
            html += (
                f'<span style="font-size:{original}px;color:{color};">{escape(text[:split])}</span>'
                f'<span style="font-size:{original}px;color:#acc8e8;font-style:italic;">{escape(text[split:])}</span>'
            )
        doc.setHtml(f"<b>{html}</b>" if latest and not translation else html)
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
        painter.setClipRect(opt.rect)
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
        h = max(TABLE_MIN_ROW_HEIGHT_PX, ceil(doc.size().height()) + 3)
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
    """시각과 번역·원문을 한 행으로 묶은 자막 보기."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._segments: list[dict[str, Any]] = []
        self._speaker_names: dict[str, str] = {}
        self.caption_size = 20
        self.show_original = True

        font = QFont()
        font.setPointSize(TABLE_FONT_SIZE_PT)
        self.setFont(font)

        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setShowGrid(False)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setWordWrap(True)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(TABLE_MIN_ROW_HEIGHT_PX)
        self.verticalHeader().setMinimumSectionSize(TABLE_MIN_ROW_HEIGHT_PX)

        self._text_delegate = PartialItalicTextDelegate(self)
        self.setColumnCount(2)
        self.setColumnWidth(0, 72)
        self.setItemDelegateForColumn(1, self._text_delegate)
        header = self.horizontalHeader()
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.hide()
        self._reflow = QTimer(self)
        self._reflow.setSingleShot(True)
        self._reflow.timeout.connect(self._resize_rows)
        header.sectionResized.connect(self._schedule_resize)
        self.cellDoubleClicked.connect(self._on_row_activated)

    def _schedule_resize(self, column: int, old: int, new: int) -> None:
        if column == 1 and old != new:
            self._reflow.start(60)

    def _resize_rows(self) -> None:
        follow = self.is_at_bottom()
        self.resizeRowsToContents()
        self.updateGeometries()
        if follow:
            self.scrollToBottom()

    def set_caption_size(self, size: int) -> None:
        self.caption_size = min(30, max(14, size))
        self._resize_rows()
        self.viewport().update()

    def set_show_original(self, show: bool) -> None:
        self.show_original = show
        self._resize_rows()
        self.viewport().update()

    def is_at_bottom(self) -> bool:
        sb = self.verticalScrollBar()
        if sb.maximum() <= 0:
            return True
        return sb.value() >= sb.maximum() - 2

    def set_transcript(
        self,
        segments: list[dict[str, Any]],
        speaker_names: dict[str, str] | None = None,
    ) -> None:
        """대화 기록을 표에 반영한다. 맨 아래를 보고 있을 때만 자동 스크롤한다 (명세서 6장)."""
        was_at_bottom = self.is_at_bottom()
        prev_scroll = self.verticalScrollBar().value()

        previous = self._segments
        self._segments = [dict(s) for s in segments]
        self._speaker_names = dict(speaker_names or {})

        self.setUpdatesEnabled(False)
        try:
            self.setRowCount(len(self._segments))
            for row, seg in enumerate(self._segments):
                # 새 행이 추가되면 직전 마지막 행도 일반 글자 크기로 되돌린다.
                if row < min(len(previous), len(segments)) - 1 and previous[row] == seg:
                    continue
                time_item = QTableWidgetItem(format_timestamp(seg.get("start", 0.0)))
                time_item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
                time_item.setForeground(QColor("#68dfcb" if row == len(segments) - 1 else "#92a3bc"))
                font = time_item.font()
                font.setPixelSize(12)
                time_item.setFont(font)
                self.setItem(row, 0, time_item)

                text = str(seg.get("text") or "").strip()
                item = QTableWidgetItem(text)
                item.setData(ROLE_PROVISIONAL, bool(seg.get("provisional")))
                item.setData(ROLE_STABLE_LEN, int(seg.get("stable_len") or 0))
                if not seg.get("translation_source") or seg["translation_source"].strip() == text:
                    item.setData(ROLE_TRANSLATION, str(seg.get("translation") or "").strip())
                self.setItem(row, 1, item)
                self.resizeRowToContents(row)
        finally:
            self.setUpdatesEnabled(True)

        self.updateGeometries()
        if was_at_bottom and self.rowCount() > 0:
            self.scrollToBottom()
        else:
            self.verticalScrollBar().setValue(min(prev_scroll, self.verticalScrollBar().maximum()))

    def clear_transcript(self) -> None:
        self._segments = []
        self._speaker_names = {}
        self.setRowCount(0)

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
        """선택된 행들의 시간·원문·번역을 탭 구분 텍스트로 클립보드에 복사한다 (명세서 10.1)."""
        selected_rows = sorted({idx.row() for idx in self.selectedIndexes()})
        if not selected_rows:
            return ""
        lines: list[str] = []
        for row in selected_rows:
            item = self.item(row, 1)
            cols = [self.item(row, 0).text(), item.text()]
            if item.data(ROLE_TRANSLATION):
                cols.append(item.data(ROLE_TRANSLATION))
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
