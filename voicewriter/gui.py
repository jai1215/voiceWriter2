"""VoiceWriter 메인 윈도우 (PySide6) — 명세서 전 영역 및 동시 작업 상태 관리."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from voicewriter import __version__
from voicewriter.audio import AudioDeviceInfo, list_audio_devices, validate_device_selection
from voicewriter.capture import AudioRecorder
from voicewriter.compute import detect_hardware
from voicewriter.config import (
    AUDIO_LEVEL_UPDATE_MS,
    AppPaths,
    AppSettings,
    COMPUTE_OPTIONS,
    DEFAULT_WINDOW_HEIGHT,
    DEFAULT_WINDOW_WIDTH,
    FINAL_MODEL_OPTIONS,
    LANGUAGE_OPTIONS,
    LIVE_INTERVAL_OPTIONS,
    LIVE_MODEL_OPTIONS,
    MIN_WINDOW_HEIGHT,
    MIN_WINDOW_WIDTH,
    SPEAKER_COUNT_OPTIONS,
    SUPPORTED_IMPORT_EXTENSIONS,
    TRANSLATION_MODEL_OPTIONS,
)
from voicewriter.jobs import JobManager
from voicewriter.live import LiveTranscriber
from voicewriter.models import delete_model, is_model_ready, list_manageable_models
from voicewriter.runtime import get_app_paths, open_in_explorer, setup_logging
from voicewriter.storage import SessionStorage, format_duration_hms, format_timestamp
from voicewriter.transcript_table import TranscriptTableWidget

logger = logging.getLogger("voicewriter.gui")


class _EventBridge(QObject):
    """백그라운드 스레드 이벤트를 안전하게 Qt 메인 UI 스레드로 전달한다."""

    job_event = Signal(dict)
    live_segments = Signal(str, list, float)
    live_status = Signal(str, str)
    live_error = Signal(str, str)
    live_finalized = Signal(str)
    capture_error = Signal(str, str)


class SpeakerRenameDialog(QDialog):
    """최종 전사 기록의 화자 표시 이름을 변경하는 다이얼로그 (명세서 7.2, 10.1)."""

    def __init__(
        self,
        speaker_ids: list[str],
        current_names: dict[str, str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("화자 이름 변경")
        self.resize(440, max(200, 80 + len(speaker_ids) * 38))
        self._edits: dict[str, QLineEdit] = {}

        layout = QVBoxLayout(self)
        form = QFormLayout()
        for spk_id in speaker_ids:
            edit = QLineEdit(current_names.get(spk_id, ""))
            edit.setPlaceholderText(spk_id)
            form.addRow(spk_id, edit)
            self._edits[spk_id] = edit
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_names(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for spk_id, edit in self._edits.items():
            val = edit.text().strip()
            if val:
                result[spk_id] = val
        return result


class ModelManagerDialog(QDialog):
    """로컬 AI 모델 설치 및 삭제 관리 다이얼로그."""

    def __init__(self, parent: "VoiceWriterWindow") -> None:
        super().__init__(parent)
        self._win = parent
        self.setWindowTitle("모델 관리 (설치 · 삭제)")
        self.resize(760, 480)

        layout = QVBoxLayout(self)
        self.lbl_status = QLabel("설치된 모델은 오프라인에서 즉시 사용되며, 필요 없는 모델은 삭제해 용량을 확보할 수 있습니다.")
        self.lbl_status.setStyleSheet("color: #94a3b8;")
        layout.addWidget(self.lbl_status)

        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(["분류", "모델명", "상태", "용량", "작업"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(38)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(4, 150)
        layout.addWidget(self.table, stretch=1)

        bottom = QHBoxLayout()
        self.btn_prepare_default = QPushButton("현재 설정 모델 일괄 설치")
        self.btn_prepare_default.clicked.connect(self._on_prepare_selected)
        btn_refresh = QPushButton("새로고침")
        btn_refresh.clicked.connect(self.refresh)
        btn_close = QPushButton("닫기")
        btn_close.clicked.connect(self.accept)

        bottom.addWidget(self.btn_prepare_default)
        bottom.addWidget(btn_refresh)
        bottom.addStretch(1)
        bottom.addWidget(btn_close)
        layout.addLayout(bottom)

        self.refresh()

    def refresh(self) -> None:
        rows = list_manageable_models(self._win.paths)
        busy = self._win.job_manager.has_active_or_pending_jobs() or (self._win._recorder is not None)
        self.btn_prepare_default.setEnabled(not busy)

        self.table.setRowCount(len(rows))
        for r, info in enumerate(rows):
            key = info["key"]
            installed = bool(info["installed"])

            self.table.setItem(r, 0, QTableWidgetItem(info["category"]))
            self.table.setItem(r, 1, QTableWidgetItem(info["name"]))

            st_item = QTableWidgetItem("● 설치됨" if installed else "미설치")
            st_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(r, 2, st_item)

            sz_item = QTableWidgetItem(info["size_text"])
            sz_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(r, 3, sz_item)

            cell = QWidget()
            cell.setStyleSheet("background: transparent;")
            hl = QHBoxLayout(cell)
            hl.setContentsMargins(6, 3, 6, 3)
            hl.setSpacing(6)

            btn_install = QPushButton("설치")
            btn_install.setFixedHeight(26)
            btn_install.setEnabled((not installed) and (not busy))
            btn_install.clicked.connect(lambda _=False, k=key, n=info["name"]: self._on_install(k, n))

            btn_delete = QPushButton("삭제")
            btn_delete.setFixedHeight(26)
            btn_delete.setEnabled(installed and (not busy))
            btn_delete.clicked.connect(lambda _=False, k=key, n=info["name"]: self._on_delete(k, n))

            hl.addWidget(btn_install)
            hl.addWidget(btn_delete)
            self.table.setCellWidget(r, 4, cell)

    def _on_install(self, model_key: str, model_name: str) -> None:
        settings = self._win._collect_settings()
        ok, msg = self._win.job_manager.enqueue(
            "install_model",
            "",
            settings,
            label=f"모델 설치 ({model_name})",
            extra={"model_key": model_key},
        )
        if not ok:
            QMessageBox.information(self, "모델 설치", msg)
        else:
            self.lbl_status.setText(f"'{model_name}' 설치를 시작했습니다...")
        self.refresh()

    def _on_delete(self, model_key: str, model_name: str) -> None:
        reply = QMessageBox.question(
            self,
            "모델 삭제 확인",
            f"'{model_name}' 모델 파일을 로컬 디스크에서 삭제하시겠습니까?\n(필요할 때 다시 설치할 수 있습니다.)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            deleted = delete_model(self._win.paths, model_key)
            if deleted:
                self.lbl_status.setText(f"'{model_name}' 모델을 삭제했습니다.")
            else:
                self.lbl_status.setText(f"'{model_name}' 모델이 이미 존재하지 않습니다.")
        except Exception as exc:
            QMessageBox.warning(self, "모델 삭제 오류", str(exc))
        self.refresh()

    def _on_prepare_selected(self) -> None:
        settings = self._win._collect_settings()
        ok, msg = self._win.job_manager.enqueue("prepare_models", "", settings, label="선택 모델 일괄 설치")
        if not ok:
            QMessageBox.information(self, "모델 설치", msg)
        else:
            self.lbl_status.setText("현재 설정된 모델 일괄 설치를 시작했습니다...")
        self.refresh()


class VoiceWriterWindow(QMainWindow):
    """VoiceWriter 메인 창."""

    def __init__(self, paths: AppPaths | None = None) -> None:
        super().__init__()
        self.paths = paths or get_app_paths()
        setup_logging(self.paths)
        self.storage = SessionStorage(self.paths)
        self.settings = AppSettings()
        self.hw_info = detect_hardware()

        self.setWindowTitle(f"VoiceWriter v{__version__} — Windows 음성 녹음 · 자막 · 번역")
        self.resize(DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT)
        self.setMinimumSize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)

        # 런타임 상태 (녹음 상태와 백그라운드 변환 상태를 독립 관리 — 명세서 5.1)
        self._mic_devices: list[AudioDeviceInfo] = []
        self._sys_devices: list[AudioDeviceInfo] = []
        self._recorder: AudioRecorder | None = None
        self._recording_session_id: str | None = None
        self._recording_transition: bool = False  # 시작/원본 저장 중 버튼 잠시 비활성화
        self._live_transcribers: dict[str, LiveTranscriber] = {}

        self._viewed_session_id: str | None = None
        self._viewed_transcript_kind: str = "none"
        self._viewed_transcript_data: dict[str, Any] | None = None

        # 기록 목록 내 인라인 변환 진행 바 / ETA 상태 관리
        self._active_job_session_id: str = ""
        self._active_job_started_at: float | None = None
        self._active_job_percent: int = 0
        self._active_job_stage: str = ""
        self._session_durations: dict[str, float] = {}
        self._row_progress_bars: dict[str, QProgressBar] = {}
        self._row_eta_labels: dict[str, QLabel] = {}
        self._model_dialog: ModelManagerDialog | None = None

        self._bridge = _EventBridge()
        self._bridge.job_event.connect(self._on_job_event)
        self._bridge.live_segments.connect(self._on_live_segments)
        self._bridge.live_status.connect(self._on_live_status)
        self._bridge.live_error.connect(self._on_live_error)
        self._bridge.live_finalized.connect(self._on_live_finalized)
        self._bridge.capture_error.connect(self._on_capture_error)

        self.job_manager = JobManager(
            self.paths,
            on_event=lambda ev: self._bridge.job_event.emit(ev),
        )

        self._build_ui()
        self._apply_styles()
        self._refresh_devices()
        self._refresh_session_list()
        self._sync_ui_states()

        # 100ms 주기 음량 미터 & 경과 시간 타이머 (명세서 4.3)
        self._meter_timer = QTimer(self)
        self._meter_timer.setInterval(AUDIO_LEVEL_UPDATE_MS)
        self._meter_timer.timeout.connect(self._update_audio_meters)
        self._meter_timer.start()

    # ------------------------------------------------------------------
    # UI 구성
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # 자막 표시 도구와 녹음 입력을 분리한다.
        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        # 1-A. 입력 장치 박스
        input_box = QGroupBox("입력 장치 (WASAPI)")
        input_grid = QGridLayout(input_box)
        input_grid.setSpacing(6)

        self.cmb_mic = QComboBox()
        self.cmb_mic.setMinimumWidth(230)
        self.bar_mic = QProgressBar()
        self.bar_mic.setRange(0, 100)
        self.bar_mic.setValue(0)
        self.bar_mic.setTextVisible(False)
        self.bar_mic.setFixedHeight(12)
        self.bar_mic.setFixedWidth(110)
        self.lbl_mic_status = QLabel("녹음 시작 후 입력 표시")
        self.lbl_mic_status.setMinimumWidth(145)

        self.cmb_sys = QComboBox()
        self.cmb_sys.setMinimumWidth(230)
        self.bar_sys = QProgressBar()
        self.bar_sys.setRange(0, 100)
        self.bar_sys.setValue(0)
        self.bar_sys.setTextVisible(False)
        self.bar_sys.setFixedHeight(12)
        self.bar_sys.setFixedWidth(110)
        self.lbl_sys_status = QLabel("녹음 시작 후 입력 표시")
        self.lbl_sys_status.setMinimumWidth(145)

        self.btn_refresh_devices = QPushButton("장치 새로고침")
        self.btn_refresh_devices.clicked.connect(self._refresh_devices)

        input_grid.addWidget(QLabel("마이크"), 0, 0)
        input_grid.addWidget(self.cmb_mic, 0, 1)
        input_grid.addWidget(self.bar_mic, 0, 2)
        input_grid.addWidget(self.lbl_mic_status, 0, 3)
        input_grid.addWidget(self.btn_refresh_devices, 0, 4, 2, 1)

        input_grid.addWidget(QLabel("PC 소리"), 1, 0)
        input_grid.addWidget(self.cmb_sys, 1, 1)
        input_grid.addWidget(self.bar_sys, 1, 2)
        input_grid.addWidget(self.lbl_sys_status, 1, 3)
        self.input_box = input_box
        input_box.setVisible(self.settings.settings_expanded)

        self.cmb_input = QComboBox()
        self.cmb_input.addItem("마이크 + PC 소리", (True, True))
        self.cmb_input.addItem("PC 소리만", (False, True))
        self.cmb_input.addItem("마이크만", (True, False))
        self.cmb_input.setToolTip("녹음 입력")
        self._set_combo_by_data(self.cmb_input, (self.settings.mic_enabled, self.settings.system_enabled))

        rec_row = QHBoxLayout()
        self.btn_record = QPushButton("● 녹음 시작")
        self.btn_record.setObjectName("primaryRecordBtn")
        self.btn_record.setMinimumHeight(34)
        self.btn_record.clicked.connect(self._on_start_recording)

        self.btn_pause = QPushButton("⏸ 일시정지")
        self.btn_pause.setObjectName("pauseRecordBtn")
        self.btn_pause.setMinimumHeight(34)
        self.btn_pause.clicked.connect(self._on_toggle_pause)

        self.btn_stop = QPushButton("■ 종료 · 저장")
        self.btn_stop.setObjectName("stopRecordBtn")
        self.btn_stop.setMinimumHeight(34)
        self.btn_stop.clicked.connect(self._on_stop_recording)

        self.lbl_timer = QLabel("00:00:00")
        self.lbl_timer.setObjectName("timerLabel")
        self.lbl_timer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_timer.setMinimumWidth(86)

        self.btn_history = QPushButton("☰  대화 목록")
        self.btn_history.setCheckable(True)
        self.btn_history.toggled.connect(self._toggle_history)
        self.lbl_current_session = QLabel("선택된 기록 없음")
        self.lbl_current_session.setMinimumWidth(0)
        self.lbl_current_session.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.btn_latest = QPushButton("↓ 최신 자막")
        self.btn_latest.hide()
        self.chk_original = QCheckBox("원문 함께 보기")
        self.chk_original.setChecked(True)
        self.chk_original.setToolTip("한국어 번역이 있는 문장의 원문 표시")
        self.btn_smaller = QPushButton("가−")
        self.btn_larger = QPushButton("가+")
        self.lbl_size = QLabel("20px")
        self.btn_smaller.clicked.connect(lambda: self._resize_captions(-2))
        self.btn_larger.clicked.connect(lambda: self._resize_captions(2))

        self.btn_import = QPushButton("파일 가져오기")
        self.btn_import.clicked.connect(self._on_import_file)

        self.btn_prepare_models = QPushButton("모델 관리")
        self.btn_prepare_models.clicked.connect(self._on_open_model_manager)

        self.chk_translate = QCheckBox("영어 → 한국어")
        self.chk_translate.setChecked(self.settings.translate_en_to_ko)
        self.chk_translate.toggled.connect(self._on_translate_toggled)

        self.btn_toggle_settings = QPushButton("설정 ▾")
        self.btn_toggle_settings.setCheckable(True)
        self.btn_toggle_settings.setChecked(self.settings.settings_expanded)
        self.btn_toggle_settings.toggled.connect(self._on_toggle_settings)

        top_row.addWidget(self.btn_history)
        top_row.addWidget(self.lbl_current_session, stretch=1)
        for widget in (self.btn_latest, self.chk_original, self.btn_smaller, self.lbl_size,
                       self.btn_larger, self.btn_import, self.btn_prepare_models, self.btn_toggle_settings):
            top_row.addWidget(widget)
        root.addLayout(top_row)
        root.addWidget(input_box)

        # 2. 접이식 설정 패널 (기본 접힘 — 명세서 2장)
        self.settings_panel = QGroupBox("상세 설정")
        self.settings_panel.setVisible(self.settings.settings_expanded)
        s_grid = QGridLayout(self.settings_panel)
        s_grid.setSpacing(8)

        self.cmb_language = QComboBox()
        for val, lbl in LANGUAGE_OPTIONS:
            self.cmb_language.addItem(lbl, val)
        self._set_combo_by_data(self.cmb_language, self.settings.language)

        self.chk_live = QCheckBox("실시간 자막 사용")
        self.chk_live.setChecked(self.settings.live_enabled)

        self.cmb_live_model = QComboBox()
        for val, lbl in LIVE_MODEL_OPTIONS:
            self.cmb_live_model.addItem(lbl, val)
        self._set_combo_by_data(self.cmb_live_model, self.settings.live_model)
        self.cmb_live_model.currentIndexChanged.connect(self._on_live_model_changed)

        self.cmb_live_interval = QComboBox()
        for val, lbl in LIVE_INTERVAL_OPTIONS:
            self.cmb_live_interval.addItem(lbl, val)
        self._set_combo_by_data(self.cmb_live_interval, self.settings.live_interval)

        self.chk_transcribe_on_stop = QCheckBox("종료 후 전체 변환")
        self.chk_transcribe_on_stop.setChecked(self.settings.transcribe_on_stop)

        self.cmb_final_model = QComboBox()
        for val, lbl in FINAL_MODEL_OPTIONS:
            self.cmb_final_model.addItem(lbl, val)
        self._set_combo_by_data(self.cmb_final_model, self.settings.final_model)

        self.cmb_speakers = QComboBox()
        for val, lbl in SPEAKER_COUNT_OPTIONS:
            self.cmb_speakers.addItem(lbl, val)
        self._set_combo_by_data(self.cmb_speakers, self.settings.speaker_count)

        self.cmb_stt_compute = QComboBox()
        for val, lbl in COMPUTE_OPTIONS:
            self.cmb_stt_compute.addItem(lbl, val)
        self._set_combo_by_data(self.cmb_stt_compute, self.settings.stt_compute)

        self.cmb_diar_compute = QComboBox()
        for val, lbl in COMPUTE_OPTIONS:
            self.cmb_diar_compute.addItem(lbl, val)
        self._set_combo_by_data(self.cmb_diar_compute, self.settings.diarization_compute)

        self.cmb_trans_model = QComboBox()
        for val, lbl in TRANSLATION_MODEL_OPTIONS:
            self.cmb_trans_model.addItem(lbl, val)
        self._set_combo_by_data(self.cmb_trans_model, self.settings.translation_model)

        self.lbl_hw_info = QLabel(f"감지된 연산 장치: {self.hw_info.summary_text()}")
        self.lbl_hw_info.setObjectName("hwBadge")

        s_grid.addWidget(QLabel("음성 인식 언어"), 0, 0)
        s_grid.addWidget(self.cmb_language, 0, 1)
        s_grid.addWidget(self.chk_live, 0, 2)
        s_grid.addWidget(QLabel("실시간 자막 모델"), 0, 3)
        s_grid.addWidget(self.cmb_live_model, 0, 4)
        s_grid.addWidget(QLabel("자막 갱신 간격"), 0, 5)
        s_grid.addWidget(self.cmb_live_interval, 0, 6)

        s_grid.addWidget(self.chk_transcribe_on_stop, 1, 0, 1, 2)
        s_grid.addWidget(QLabel("최종 변환 모델"), 1, 2)
        s_grid.addWidget(self.cmb_final_model, 1, 3)
        s_grid.addWidget(QLabel("입력별 화자 수"), 1, 4)
        s_grid.addWidget(self.cmb_speakers, 1, 5, 1, 2)

        s_grid.addWidget(QLabel("음성 인식 연산"), 2, 0)
        s_grid.addWidget(self.cmb_stt_compute, 2, 1)
        s_grid.addWidget(QLabel("화자 구분 연산"), 2, 2)
        s_grid.addWidget(self.cmb_diar_compute, 2, 3)
        s_grid.addWidget(QLabel("번역 모델"), 2, 4)
        s_grid.addWidget(self.cmb_trans_model, 2, 5, 1, 2)

        s_grid.addWidget(self.lbl_hw_info, 3, 0, 1, 7)
        root.addWidget(self.settings_panel)

        # 3. 중앙 메인 영역: 왼쪽 기록 목록 + 오른쪽 대화 기록 표 & 도구
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.history_panel = left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)
        left_header = QHBoxLayout()
        left_header.addWidget(QLabel("<b>기록 목록</b> (최근 60개)"))
        btn_refresh_list = QPushButton("새로고침")
        btn_refresh_list.setFixedWidth(72)
        btn_refresh_list.clicked.connect(self._refresh_session_list)
        left_header.addWidget(btn_refresh_list)
        left_layout.addLayout(left_header)

        self.session_list = QListWidget()
        self.session_list.itemClicked.connect(self._on_session_item_clicked)
        left_layout.addWidget(self.session_list)

        folder_row = QHBoxLayout()
        btn_open_rec = QPushButton("녹음 폴더 열기")
        btn_open_rec.clicked.connect(lambda: open_in_explorer(self.paths.recordings_dir))
        btn_open_log = QPushButton("로그 폴더 열기")
        btn_open_log.clicked.connect(lambda: open_in_explorer(self.paths.logs_dir))
        folder_row.addWidget(btn_open_rec)
        folder_row.addWidget(btn_open_log)
        left_layout.addLayout(folder_row)
        splitter.addWidget(left_panel)
        splitter.setChildrenCollapsible(False)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)

        self.session_actions = QWidget()
        tools_row = QHBoxLayout(self.session_actions)
        tools_row.setContentsMargins(0, 0, 0, 0)
        tools_row.setSpacing(5)

        self.btn_retranscribe = QPushButton("다시 변환")
        self.btn_retranscribe.clicked.connect(self._on_retranscribe)

        self.btn_translate_session = QPushButton("번역")
        self.btn_translate_session.clicked.connect(self._on_translate_session)

        self.btn_rename_speakers = QPushButton("화자 이름")
        self.btn_rename_speakers.clicked.connect(self._on_rename_speakers)

        self.chk_exclude_time = QCheckBox("시간 제외")
        self.chk_exclude_time.setChecked(self.settings.exclude_timestamps_on_export)

        self.btn_export = QPushButton("내보내기")
        self.btn_export.clicked.connect(self._on_export)

        tools_row.addWidget(self.btn_retranscribe)
        tools_row.addWidget(self.btn_translate_session)
        tools_row.addWidget(self.btn_rename_speakers)
        tools_row.addWidget(self.chk_exclude_time)
        tools_row.addWidget(self.btn_export)
        rec_row.addWidget(self.cmb_input)
        rec_row.addWidget(self.chk_translate)
        rec_row.addStretch()
        rec_row.addWidget(self.session_actions)
        rec_row.addWidget(self.lbl_timer)
        rec_row.addWidget(self.btn_record)
        rec_row.addWidget(self.btn_pause)
        rec_row.addWidget(self.btn_stop)

        self.transcript_table = TranscriptTableWidget()
        self.chk_original.toggled.connect(self.transcript_table.set_show_original)
        self.btn_latest.clicked.connect(self.transcript_table.scrollToBottom)
        scroll = self.transcript_table.verticalScrollBar()
        scroll.valueChanged.connect(self._sync_latest_button)
        scroll.rangeChanged.connect(self._sync_latest_button)
        right_layout.addWidget(self.transcript_table, stretch=1)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([270, 900])
        left_panel.hide()
        root.addWidget(splitter, stretch=1)
        root.addLayout(rec_row)

        # 4. 하단 상태 표시 바 (녹음/자막 상태 + 대기 건수 + 작업 취소 — 변환 바는 기록 목록 항목 내부에 표시)
        status_frame = QFrame()
        status_frame.setFrameShape(QFrame.Shape.StyledPanel)
        st_layout = QHBoxLayout(status_frame)
        st_layout.setContentsMargins(10, 6, 10, 6)
        st_layout.setSpacing(12)

        self.lbl_live_status = QLabel("녹음 대기")
        self.lbl_live_latency = QLabel("자막 지연: -")
        self.lbl_job_stage = QLabel("변환 대기")
        self.lbl_queue_count = QLabel("대기: 0건")
        self.btn_cancel_job = QPushButton("작업 취소")
        self.btn_cancel_job.clicked.connect(self._on_cancel_job)

        st_layout.addWidget(self.lbl_live_status, stretch=2)
        st_layout.addWidget(self.lbl_live_latency)
        st_layout.addWidget(self.lbl_job_stage, stretch=2)
        st_layout.addWidget(self.lbl_queue_count)
        st_layout.addWidget(self.btn_cancel_job)
        root.addWidget(status_frame)

    def _apply_styles(self) -> None:
        check_svg = (Path(__file__).resolve().parent / "assets" / "check.svg").as_posix()
        self.setStyleSheet(
            f"""
            QMainWindow, QDialog, QWidget {{
                background-color: #0f1117;
                color: #e6edf3;
                font-family: "Malgun Gothic", "Segoe UI", sans-serif;
            }}
            QGroupBox {{
                font-weight: 600;
                border: 1px solid #262c3a;
                border-radius: 8px;
                margin-top: 10px;
                padding: 12px 10px 10px 10px;
                background-color: #161a23;
                color: #cbd5e1;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
                color: #93c5fd;
                background-color: #0f1117;
            }}
            QLabel {{
                background-color: transparent;
                color: #e6edf3;
            }}
            QCheckBox {{
                background-color: transparent;
                color: #e6edf3;
                spacing: 7px;
            }}
            QCheckBox::indicator {{
                width: 18px;
                height: 18px;
                border-radius: 4px;
                border: 2px solid #4b5563;
                background-color: #11151f;
            }}
            QCheckBox::indicator:unchecked:hover {{
                border: 2px solid #818cf8;
                background-color: #1c2233;
            }}
            QCheckBox::indicator:checked {{
                background-color: #4f46e5;
                border: 2px solid #6366f1;
                image: url({check_svg});
            }}
            QCheckBox::indicator:checked:hover {{
                background-color: #4338ca;
                border: 2px solid #818cf8;
                image: url({check_svg});
            }}
            QCheckBox::indicator:disabled {{
                border: 2px solid #2a3142;
                background-color: #151922;
            }}
            QCheckBox:disabled {{
                color: #64748b;
            }}
            QComboBox, QLineEdit, QPlainTextEdit {{
                background-color: #1c212e;
                color: #e6edf3;
                border: 1px solid #2e374d;
                border-radius: 6px;
                padding: 5px 8px;
                selection-background-color: #4f46e5;
                selection-color: #ffffff;
            }}
            QComboBox:hover, QLineEdit:hover {{
                border: 1px solid #4b587c;
            }}
            QComboBox:focus, QLineEdit:focus {{
                border: 1px solid #6366f1;
            }}
            QComboBox:disabled {{
                background-color: #141821;
                color: #64748b;
                border: 1px solid #222836;
            }}
            QComboBox::drop-down {{
                border: none;
                width: 24px;
            }}
            QComboBox QAbstractItemView {{
                background-color: #1c212e;
                color: #e6edf3;
                border: 1px solid #3b465e;
                selection-background-color: #3730a3;
                selection-color: #ffffff;
                outline: none;
            }}
            QPushButton {{
                padding: 6px 12px;
                border: 1px solid #2f384e;
                border-radius: 6px;
                background-color: #1f2636;
                color: #e6edf3;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: #2a3347;
                border: 1px solid #475569;
            }}
            QPushButton:pressed {{
                background-color: #181e2c;
            }}
            QPushButton:checked {{
                background-color: #312e81;
                border: 1px solid #6366f1;
                color: #ffffff;
            }}
            QPushButton:disabled {{
                color: #556075;
                background-color: #151922;
                border: 1px solid #222836;
            }}
            QPushButton#primaryRecordBtn {{
                background-color: #e11d48;
                color: #ffffff;
                border: 1px solid #f43f5e;
                font-weight: 700;
            }}
            QPushButton#primaryRecordBtn:hover {{
                background-color: #be123c;
            }}
            QPushButton#primaryRecordBtn:disabled {{
                background-color: #4c1d28;
                border: 1px solid #5c2432;
                color: #9ca3af;
            }}
            QPushButton#pauseRecordBtn {{
                background-color: #b45309;
                color: #ffffff;
                border: 1px solid #d97706;
                font-weight: 700;
            }}
            QPushButton#pauseRecordBtn:hover {{
                background-color: #92400e;
            }}
            QPushButton#pauseRecordBtn:disabled {{
                background-color: #1f232e;
                border: 1px solid #2a3142;
                color: #556075;
            }}
            QPushButton#stopRecordBtn {{
                background-color: #334155;
                color: #ffffff;
                border: 1px solid #475569;
                font-weight: 700;
            }}
            QPushButton#stopRecordBtn:hover {{
                background-color: #475569;
            }}
            QPushButton#stopRecordBtn:disabled {{
                background-color: #1a202c;
                border: 1px solid #262c3a;
                color: #556075;
            }}
            QPushButton#rowConvertBtn {{
                padding: 2px 8px;
                font-size: 9pt;
                background-color: #25304a;
                border: 1px solid #3b4b70;
                border-radius: 4px;
                color: #dbeafe;
            }}
            QPushButton#rowConvertBtn:hover {{
                background-color: #3730a3;
                border: 1px solid #6366f1;
                color: #ffffff;
            }}
            QPushButton#rowConvertBtn:disabled {{
                background-color: #161a23;
                border: 1px solid #242b3b;
                color: #64748b;
            }}
            QLabel#timerLabel {{
                font-family: Consolas, "Cascadia Mono", monospace;
                font-size: 16pt;
                font-weight: 700;
                color: #f8fafc;
                background-color: #1c212e;
                border: 1px solid #2e374d;
                border-radius: 6px;
                padding: 2px 8px;
            }}
            QLabel#hwBadge {{
                color: #818cf8;
                font-weight: 600;
                padding-top: 4px;
            }}
            QProgressBar {{
                background-color: #1c212e;
                border: 1px solid #2e374d;
                border-radius: 5px;
                text-align: center;
                color: #e6edf3;
            }}
            QProgressBar::chunk {{
                background-color: #10b981;
                border-radius: 4px;
            }}
            QTableWidget {{
                background-color: #131720;
                alternate-background-color: #171c28;
                color: #e6edf3;
                gridline-color: #232a3b;
                border: 1px solid #262c3a;
                border-radius: 8px;
                selection-background-color: #283556;
                selection-color: #ffffff;
            }}
            QHeaderView::section {{
                background-color: #1a202e;
                color: #cbd5e1;
                font-weight: 600;
                padding: 6px 8px;
                border: none;
                border-right: 1px solid #262c3a;
                border-bottom: 1px solid #2e374d;
            }}
            QListWidget {{
                background-color: #131720;
                color: #e6edf3;
                border: 1px solid #262c3a;
                border-radius: 8px;
                outline: none;
                padding: 4px;
            }}
            QListWidget::item {{
                padding: 2px 4px;
                border-radius: 5px;
            }}
            QListWidget::item:hover {{
                background-color: #1e2536;
            }}
            QListWidget::item:selected {{
                background-color: #312e81;
                color: #ffffff;
            }}
            QFrame {{
                background-color: #161a23;
                border-color: #262c3a;
                border-radius: 6px;
            }}
            QSplitter::handle {{
                background-color: #262c3a;
                width: 2px;
            }}
            QScrollBar:vertical {{
                background: #131720;
                width: 10px;
                margin: 0;
            }}
            QScrollBar::handle:vertical {{
                background: #2f384e;
                min-height: 24px;
                border-radius: 5px;
            }}
            QScrollBar::handle:vertical:hover {{
                background: #475569;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0;
            }}
            QScrollBar:horizontal {{
                background: #131720;
                height: 10px;
                margin: 0;
            }}
            QScrollBar::handle:horizontal {{
                background: #2f384e;
                min-width: 24px;
                border-radius: 5px;
            }}
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
                width: 0;
            }}
            """
        )

    # ------------------------------------------------------------------
    # 설정 동기화 & 장치 관리
    # ------------------------------------------------------------------
    @staticmethod
    def _set_combo_by_data(combo: QComboBox, value: Any) -> None:
        for i in range(combo.count()):
            if combo.itemData(i) == value:
                combo.setCurrentIndex(i)
                return

    def _collect_settings(self) -> AppSettings:
        mic_dev = self._selected_mic_device()
        sys_dev = self._selected_sys_device()
        return AppSettings(
            mic_enabled=self.cmb_input.currentData()[0],
            mic_device_index=mic_dev.index if mic_dev else None,
            mic_device_name=mic_dev.name if mic_dev else "",
            system_enabled=self.cmb_input.currentData()[1],
            system_device_index=sys_dev.index if sys_dev else None,
            system_device_name=sys_dev.name if sys_dev else "",
            language=str(self.cmb_language.currentData() or "auto"),
            live_enabled=self.chk_live.isChecked(),
            live_model=str(self.cmb_live_model.currentData() or "sensevoice"),
            live_interval=float(self.cmb_live_interval.currentData() or 1.0),
            transcribe_on_stop=self.chk_transcribe_on_stop.isChecked(),
            final_model=str(self.cmb_final_model.currentData() or "small"),
            speaker_count=str(self.cmb_speakers.currentData() or "auto"),
            stt_compute=str(self.cmb_stt_compute.currentData() or "auto"),
            diarization_compute=str(self.cmb_diar_compute.currentData() or "auto"),
            translate_en_to_ko=self.chk_translate.isChecked(),
            translation_model=str(self.cmb_trans_model.currentData() or "quickmt-en-ko"),
            exclude_timestamps_on_export=self.chk_exclude_time.isChecked(),
            settings_expanded=self.btn_toggle_settings.isChecked(),
        )

    def _selected_mic_device(self) -> AudioDeviceInfo | None:
        idx = self.cmb_mic.currentIndex()
        if 0 <= idx < len(self._mic_devices):
            return self._mic_devices[idx]
        return None

    def _selected_sys_device(self) -> AudioDeviceInfo | None:
        idx = self.cmb_sys.currentIndex()
        if 0 <= idx < len(self._sys_devices):
            return self._sys_devices[idx]
        return None

    def _refresh_devices(self) -> None:
        prev_mic = self._selected_mic_device().name if self._selected_mic_device() else None
        prev_sys = self._selected_sys_device().name if self._selected_sys_device() else None

        self._mic_devices, self._sys_devices = list_audio_devices()
        self.cmb_mic.clear()
        for d in self._mic_devices:
            self.cmb_mic.addItem(d.display_name, d.index)
        if prev_mic:
            for i, d in enumerate(self._mic_devices):
                if d.name == prev_mic:
                    self.cmb_mic.setCurrentIndex(i)
                    break

        self.cmb_sys.clear()
        for d in self._sys_devices:
            self.cmb_sys.addItem(d.display_name, d.index)
        if prev_sys:
            for i, d in enumerate(self._sys_devices):
                if d.name == prev_sys:
                    self.cmb_sys.setCurrentIndex(i)
                    break

    def _toggle_history(self, checked: bool) -> None:
        self.history_panel.setVisible(checked)
        self.btn_history.setText("☰  목록 접기" if checked else "☰  대화 목록")

    def _resize_captions(self, delta: int) -> None:
        table = self.transcript_table
        table.set_caption_size(table.caption_size + delta)
        self.lbl_size.setText(f"{table.caption_size}px")
        self.btn_smaller.setEnabled(table.caption_size > 14)
        self.btn_larger.setEnabled(table.caption_size < 30)

    def _sync_latest_button(self) -> None:
        self.btn_latest.setVisible(not self.transcript_table.is_at_bottom())

    def _on_toggle_settings(self, checked: bool) -> None:
        self.input_box.setVisible(checked)
        self.settings_panel.setVisible(checked)
        self.btn_toggle_settings.setText("설정 ▴" if checked else "설정 ▾")

    def _on_translate_toggled(self, checked: bool) -> None:
        """번역을 켜면 영어로 맞추고 한국어 전용 모델은 설치된 영어 지원 모델로 변경한다."""
        if checked:
            self._set_combo_by_data(self.cmb_language, "en")
            if self.cmb_live_model.currentData() == "zipformer-ko":
                english = next(
                    (key for key, _ in LIVE_MODEL_OPTIONS if key != "zipformer-ko" and is_model_ready(self.paths, key)),
                    "sensevoice",
                )
                self._set_combo_by_data(self.cmb_live_model, english)
                self._set_combo_by_data(self.cmb_live_interval, 1.0)

    def _on_live_model_changed(self) -> None:
        """한국어 Zipformer는 갱신 간격을 0.5초로 고정한다 (명세서 2장)."""
        is_zip = self.cmb_live_model.currentData() == "zipformer-ko"
        if is_zip:
            self._set_combo_by_data(self.cmb_live_interval, 0.5)
        self.cmb_live_interval.setEnabled((not is_zip) and (self._recorder is None))

    # ------------------------------------------------------------------
    # 녹음 시작 / 종료 · 저장 (명세서 4장, 5장, 6장)
    # ------------------------------------------------------------------
    def _on_start_recording(self) -> None:
        if self._recorder is not None or self._recording_transition:
            return

        settings = self._collect_settings()
        mic_dev = self._selected_mic_device() if settings.mic_enabled else None
        sys_dev = self._selected_sys_device() if settings.system_enabled else None

        ok, err_msg = validate_device_selection(
            mic_enabled=settings.mic_enabled,
            mic_device=mic_dev,
            system_enabled=settings.system_enabled,
            system_device=sys_dev,
        )
        if not ok:
            QMessageBox.warning(self, "입력 장치 확인", err_msg)
            return

        # 한국어 Zipformer + 영어 지정 시 안내 (명세서 6장)
        if settings.live_enabled and settings.live_model == "zipformer-ko" and settings.language == "en":
            QMessageBox.warning(
                self,
                "실시간 모델 확인",
                "한국어 Zipformer 모델은 영어 인식을 지원하지 않습니다.\n"
                "실시간 자막 모델을 SenseVoice 또는 Parakeet TDT v3로 변경하거나 언어를 한국어/자동으로 선택하세요.",
            )
            return

        self._recording_transition = True
        self._sync_ui_states()

        try:
            sid, sdir = self.storage.create_session(status="recording")
            live_tr: LiveTranscriber | None = None
            if settings.live_enabled:
                live_tr = LiveTranscriber(
                    sid,
                    self.paths,
                    settings,
                    on_segments_updated=lambda s, segs, lat: self._bridge.live_segments.emit(s, segs, lat),
                    on_status=lambda s, msg: self._bridge.live_status.emit(s, msg),
                    on_error=lambda s, msg: self._bridge.live_error.emit(s, msg),
                    on_finalized=lambda s: self._bridge.live_finalized.emit(s),
                )
                self._live_transcribers[sid] = live_tr
                live_tr.start()

            recorder = AudioRecorder(
                sid,
                sdir,
                mic_device=mic_dev,
                system_device=sys_dev,
                on_pcm_chunk=live_tr.feed_pcm if live_tr is not None else None,
                on_error=lambda s, msg: self._bridge.capture_error.emit(s, msg),
            )
            recorder.start()

            self._recorder = recorder
            self._recording_session_id = sid
            self._viewed_session_id = sid
            self._viewed_transcript_kind = "live"
            self._viewed_transcript_data = None
            self.lbl_current_session.setText(f"녹음 중: {sid}")
            self.chk_original.setEnabled(settings.translate_en_to_ko)
            self.transcript_table.clear_transcript()
            self.lbl_live_status.setText("● 녹음 중" + (" · 실시간 자막 준비" if settings.live_enabled else ""))
            self.lbl_live_latency.setText("자막 지연: -")
            self._refresh_session_list()
        except Exception as exc:
            logger.exception("녹음 시작 실패")
            QMessageBox.critical(self, "녹음 시작 오류", f"녹음을 시작하지 못했습니다:\n{exc}")
        finally:
            self._recording_transition = False
            self._sync_ui_states()

    def _on_toggle_pause(self) -> None:
        if self._recorder is None or self._recording_transition:
            return
        if self._recorder.is_paused:
            self._recorder.resume()
            self.btn_pause.setText("⏸ 일시정지")
            self.lbl_live_status.setText("● 녹음 중 (재개됨)")
        else:
            self._recorder.pause()
            self.btn_pause.setText("▶ 재개")
            self.lbl_live_status.setText("⏸ 녹음 일시정지")
        self._sync_ui_states()

    def _on_stop_recording(self) -> None:
        if self._recorder is None or self._recording_transition:
            return

        self._recording_transition = True
        self._sync_ui_states()

        recorder = self._recorder
        sid = self._recording_session_id
        settings = self._collect_settings()

        try:
            duration, tracks = recorder.stop()
            self._recorder = None
            self._recording_session_id = None

            if sid is not None:
                self.storage.update_session_status(sid, "recorded", duration=duration, tracks=tracks)

                # 실시간 자막 종료 정리는 백그라운드에서 이어서 수행 (새 녹음 바로 시작 가능 — 명세서 5.1)
                live_tr = self._live_transcribers.get(sid)
                if live_tr is not None:
                    self.job_manager.mark_session_finalizing(sid)
                    live_tr.stop_async()

                if settings.transcribe_on_stop:
                    ok, msg = self.job_manager.enqueue(
                        "transcribe",
                        sid,
                        settings,
                        label=f"전체 변환 ({sid})",
                    )
                    if not ok:
                        logger.warning("변환 대기열 등록 생략(%s): %s", sid, msg)

                self.lbl_live_status.setText("녹음 저장 완료 · 대기")
                self.lbl_live_latency.setText("자막 지연: -")
                self._refresh_session_list()
        except Exception as exc:
            logger.exception("녹음 종료 실패")
            QMessageBox.critical(self, "녹음 종료 오류", f"녹음을 마무리하는 중 오류가 발생했습니다:\n{exc}")
        finally:
            self._recording_transition = False
            self._sync_ui_states()

    def _on_capture_error(self, session_id: str, message: str) -> None:
        if session_id != self._recording_session_id:
            return
        QMessageBox.warning(self, "녹음 중단 안내", f"녹음 중 오류가 발생하여 안전하게 종료합니다:\n{message}")
        self._on_stop_recording()

    # ------------------------------------------------------------------
    # 음량 미터 & 경과 시간 (100ms 주기 — 명세서 4.3)
    # ------------------------------------------------------------------
    def _update_audio_meters(self) -> None:
        if self._recorder is not None and self._recorder.is_recording:
            self.lbl_timer.setText(format_duration_hms(self._recorder.elapsed_seconds))
            mic_text, mic_lv = self._recorder.get_input_status("microphone", enabled=self.cmb_input.currentData()[0])
            sys_text, sys_lv = self._recorder.get_input_status("system", enabled=self.cmb_input.currentData()[1])
        else:
            mic_text, mic_lv = "녹음 시작 후 입력 표시", 0.0
            sys_text, sys_lv = "녹음 시작 후 입력 표시", 0.0

        self.lbl_mic_status.setText(mic_text)
        self.bar_mic.setValue(int(round(mic_lv * 100)))
        self.lbl_sys_status.setText(sys_text)
        self.bar_sys.setValue(int(round(sys_lv * 100)))

        # 변환 중/대기 중 항목의 예상 남은 시간(ETA)을 부드럽게 갱신
        if self._active_job_session_id or self.job_manager.pending_count() > 0:
            self._update_session_progress_and_eta()

    # ------------------------------------------------------------------
    # 실시간 자막 이벤트 (세션 ID 일치 시에만 UI 반영 — 명세서 5.2)
    # ------------------------------------------------------------------
    def _on_live_segments(self, session_id: str, segments: list[dict[str, Any]], latency_sec: float) -> None:
        if session_id != self._viewed_session_id:
            return
        self.transcript_table.set_transcript(segments)
        if session_id == self._recording_session_id and latency_sec > 0:
            self.lbl_live_latency.setText(f"자막 지연: {latency_sec:.2f}초")

    def _on_live_status(self, session_id: str, message: str) -> None:
        if session_id == self._recording_session_id:
            self.lbl_live_status.setText(message)

    def _on_live_error(self, session_id: str, message: str) -> None:
        if session_id == self._recording_session_id:
            self.lbl_live_status.setText(f"⚠ {message}")

    def _on_live_finalized(self, session_id: str) -> None:
        self._live_transcribers.pop(session_id, None)
        self.job_manager.mark_session_finalized(session_id)
        self._refresh_session_list()
        self._sync_ui_states()

    # ------------------------------------------------------------------
    # 백그라운드 작업 이벤트 (명세서 5.2, 11장 — 기록 목록 내 진행 바 & ETA 갱신)
    # ------------------------------------------------------------------
    def _estimate_session_seconds(self, session_id: str) -> float:
        dur = max(4.0, float(self._session_durations.get(session_id, 15.0)))
        # GPU 가속 시 약 0.25x, CPU 시 약 0.8x 소요 추정
        factor = 0.25 if self.hw_info.cuda_available else 0.8
        return max(5.0, dur * factor)

    def _current_job_remaining_seconds(self) -> float:
        if not self._active_job_session_id or self._active_job_started_at is None:
            return 0.0
        elapsed = max(0.1, time.monotonic() - self._active_job_started_at)
        pct = self._active_job_percent
        if pct >= 5:
            return max(1.0, elapsed * (100.0 - pct) / float(pct))
        est_total = self._estimate_session_seconds(self._active_job_session_id)
        return max(1.0, est_total - elapsed)

    def _update_session_progress_and_eta(self) -> None:
        # 1. 현재 실행 중 세션 바 & 남은 시간 업데이트
        active_rem = 0.0
        if self._active_job_session_id:
            active_rem = self._current_job_remaining_seconds()
            bar = self._row_progress_bars.get(self._active_job_session_id)
            eta_lbl = self._row_eta_labels.get(self._active_job_session_id)
            if bar is not None:
                if self._active_job_percent < 0:
                    bar.setRange(0, 0)
                else:
                    bar.setRange(0, 100)
                    bar.setValue(self._active_job_percent)
            if eta_lbl is not None:
                eta_lbl.setText(f"{max(0, self._active_job_percent)}% · 약 {format_timestamp(active_rem)} 남음")

        # 2. 대기열 항목들 순번 + 누적 예상 완료 시간 업데이트
        queued_sids = self.job_manager.get_queued_session_order()
        cumulative_sec = active_rem
        for idx, qsid in enumerate(queued_sids, start=1):
            cumulative_sec += self._estimate_session_seconds(qsid)
            eta_lbl = self._row_eta_labels.get(qsid)
            if eta_lbl is not None:
                eta_lbl.setText(f"대기 #{idx} · 예상 약 {format_timestamp(cumulative_sec)}")

    def _on_job_event(self, ev: dict[str, Any]) -> None:
        etype = ev.get("type", "")
        sid = str(ev.get("session_id", ""))
        kind = str(ev.get("kind", ""))

        self.lbl_queue_count.setText(f"대기: {self.job_manager.pending_count()}건")

        if etype == "started":
            stage = str(ev.get("stage", "처리 중"))
            pct = int(ev.get("percent", 0))
            self.lbl_job_stage.setText(stage)
            if sid:
                self._active_job_session_id = sid
                self._active_job_started_at = time.monotonic()
                self._active_job_percent = max(0, pct)
                self._active_job_stage = stage
            self._refresh_session_list()
            self._update_session_progress_and_eta()
            self._sync_ui_states()
            return

        if etype == "progress":
            stage = str(ev.get("stage", "처리 중"))
            pct = int(ev.get("percent", 0))
            self.lbl_job_stage.setText(stage)
            if sid and sid == self._active_job_session_id:
                self._active_job_percent = pct
                self._active_job_stage = stage
                self._update_session_progress_and_eta()
            if self._model_dialog is not None and self._model_dialog.isVisible() and kind in {"prepare_models", "install_model"}:
                self._model_dialog.lbl_status.setText(stage)
            return

        if etype == "done":
            if sid and sid == self._active_job_session_id:
                self._active_job_session_id = ""
                self._active_job_started_at = None
                self._active_job_percent = 100
            self.lbl_job_stage.setText("작업 완료")
            # 현재 열어 둔 세션과 일치할 때만 표 갱신 (새 녹음 중이면 화면 유지 — 명세서 5.2)
            if sid and sid == self._viewed_session_id and self._recorder is None:
                self._open_session(sid)
            if ev.get("no_speech_detected") and sid == self._viewed_session_id:
                QMessageBox.information(self, "변환 안내", "감지된 발화가 없습니다.")
            elif kind in {"prepare_models", "install_model"}:
                if self._model_dialog is not None and self._model_dialog.isVisible():
                    self._model_dialog.lbl_status.setText("모델 설치가 완료되었습니다.")
                    self._model_dialog.refresh()
                else:
                    QMessageBox.information(self, "모델 설치 완료", "모델 설치가 완료되었습니다.")
        elif etype == "cancelled":
            if sid and sid == self._active_job_session_id:
                self._active_job_session_id = ""
                self._active_job_started_at = None
                self._active_job_percent = 0
            self.lbl_job_stage.setText("작업 취소됨")
            if sid and sid == self._viewed_session_id and self._recorder is None:
                self._open_session(sid)
        elif etype == "error":
            if sid and sid == self._active_job_session_id:
                self._active_job_session_id = ""
                self._active_job_started_at = None
                self._active_job_percent = 0
            msg = str(ev.get("message", "알 수 없는 오류"))
            diag = str(ev.get("diagnostic_file", ""))
            self.lbl_job_stage.setText(f"오류: {ev.get('stage', '')}")
            if sid:
                self.storage.update_session_status(sid, "error", error=msg)
            detail = f"{msg}\n\n진단 로그: {diag}" if diag else msg
            QMessageBox.warning(self, "작업 오류", detail)
            if self._model_dialog is not None and self._model_dialog.isVisible():
                self._model_dialog.refresh()

        self._refresh_session_list()
        self._update_session_progress_and_eta()
        self._sync_ui_states()

    # ------------------------------------------------------------------
    # 기록 목록 & 도구 (명세서 7, 8, 9, 10장)
    # ------------------------------------------------------------------
    def _refresh_session_list(self) -> None:
        sessions = self.storage.list_recent_sessions()
        self.session_list.clear()
        self._row_progress_bars.clear()
        self._row_eta_labels.clear()

        queued_order = self.job_manager.get_queued_session_order()

        for meta in sessions:
            sid = str(meta["session_id"])
            job_state = self.job_manager.get_session_job_state(sid)
            status = str(meta.get("status", "recorded"))
            dur_sec = float(meta.get("duration", 0.0))
            self._session_durations[sid] = dur_sec
            dur = format_duration_hms(dur_sec)

            if sid == self._recording_session_id:
                badge = "[녹음 중]"
            elif job_state == "running":
                badge = "[변환 중]"
            elif job_state == "finalizing":
                badge = "[정리 중]"
            elif job_state == "queued":
                badge = "[대기]"
            elif status == "transcribed" or meta.get("has_final"):
                badge = "[완료]"
            elif status == "error":
                badge = "[오류]"
            else:
                badge = "[원본]"

            show_bar_row = job_state in {"running", "queued"}
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, sid)
            item.setSizeHint(QSize(240, 56 if show_bar_row else 34))
            self.session_list.addItem(item)

            row_widget = QWidget()
            row_widget.setStyleSheet("background: transparent;")
            outer = QVBoxLayout(row_widget)
            outer.setContentsMargins(6, 3, 4, 3)
            outer.setSpacing(3)

            top_line = QHBoxLayout()
            top_line.setContentsMargins(0, 0, 0, 0)
            top_line.setSpacing(6)

            short_sid = sid[:19] if len(sid) > 19 else sid
            lbl = QLabel(f"{badge} {short_sid} ({dur})")
            lbl.setStyleSheet("background: transparent; color: #e6edf3; font-size: 9.5pt;")
            top_line.addWidget(lbl, stretch=1)

            btn_conv = QPushButton("재변환" if (status == "transcribed" or meta.get("has_final")) else "변환하기")
            btn_conv.setObjectName("rowConvertBtn")
            btn_conv.setFixedHeight(24)
            is_busy = (sid == self._recording_session_id) or (job_state != "idle")
            btn_conv.setEnabled(not is_busy)
            if job_state == "running":
                btn_conv.setText("변환 중")
            elif job_state == "queued":
                q_idx = queued_order.index(sid) + 1 if sid in queued_order else 1
                btn_conv.setText(f"대기 #{q_idx}")
            elif job_state == "finalizing":
                btn_conv.setText("정리 중")
            elif sid == self._recording_session_id:
                btn_conv.setText("녹음 중")

            btn_conv.clicked.connect(lambda _checked=False, s=sid: self._enqueue_transcribe_session(s))
            top_line.addWidget(btn_conv)
            outer.addLayout(top_line)

            if show_bar_row:
                prog_line = QHBoxLayout()
                prog_line.setContentsMargins(0, 0, 0, 0)
                prog_line.setSpacing(6)

                pbar = QProgressBar()
                pbar.setTextVisible(False)
                pbar.setFixedHeight(8)
                pbar.setRange(0, 100)
                if job_state == "running":
                    pbar.setValue(max(0, self._active_job_percent))
                    pbar.setStyleSheet(
                        "QProgressBar { background: #1c212e; border: 1px solid #2e374d; border-radius: 4px; }"
                        "QProgressBar::chunk { background: #6366f1; border-radius: 3px; }"
                    )
                else:
                    pbar.setValue(0)
                    pbar.setStyleSheet(
                        "QProgressBar { background: #1c212e; border: 1px solid #2e374d; border-radius: 4px; }"
                        "QProgressBar::chunk { background: #475569; border-radius: 3px; }"
                    )

                eta_lbl = QLabel("계산 중...")
                eta_lbl.setStyleSheet("background: transparent; color: #93c5fd; font-size: 8.5pt;")
                eta_lbl.setMinimumWidth(110)
                eta_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

                prog_line.addWidget(pbar, stretch=1)
                prog_line.addWidget(eta_lbl)
                outer.addLayout(prog_line)

                self._row_progress_bars[sid] = pbar
                self._row_eta_labels[sid] = eta_lbl

            self.session_list.setItemWidget(item, row_widget)
            if sid == self._viewed_session_id:
                self.session_list.setCurrentItem(item)

        self._update_session_progress_and_eta()

    def _enqueue_transcribe_session(self, session_id: str) -> None:
        settings = self._collect_settings()
        ok, msg = self.job_manager.enqueue(
            "transcribe",
            session_id,
            settings,
            label=f"전체 변환 ({session_id})",
        )
        if not ok:
            QMessageBox.information(self, "변환", msg)
        self._refresh_session_list()
        self._sync_ui_states()

    def _on_session_item_clicked(self, item: QListWidgetItem) -> None:
        if self._recorder is not None:
            return  # 녹음 진행 중에는 다른 기록 열기 비활성화 (명세서 5.3)
        sid = str(item.data(Qt.ItemDataRole.UserRole))
        self._open_session(sid)

    def _open_session(self, session_id: str) -> None:
        self._viewed_session_id = session_id
        kind, data = self.storage.load_best_transcript(session_id)
        self._viewed_transcript_kind = kind
        self._viewed_transcript_data = data

        kind_labels = {
            "final": "최종 기록",
            "partial": "중간 기록",
            "live_translated": "실시간 기록(번역)",
            "live": "실시간 기록",
            "none": "변환 전 원본",
        }
        self.lbl_current_session.setText(f"{session_id} · {kind_labels.get(kind, kind)}")

        if data is not None:
            segs = data.get("segments", [])
            spk_names = data.get("speaker_names", {})
            show_tr = bool(data.get("translation_requested")) or any(
                bool(str(s.get("translation", "")).strip()) for s in segs
            )
            self.chk_original.setEnabled(show_tr)
            self.transcript_table.set_transcript(segs, spk_names)
        else:
            self.chk_original.setEnabled(False)
            self.transcript_table.clear_transcript()

        self._sync_ui_states()

    def _on_import_file(self) -> None:
        exts = " ".join(f"*{e}" for e in SUPPORTED_IMPORT_EXTENSIONS)
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "오디오 / 비디오 파일 가져오기",
            "",
            f"미디어 파일 ({exts});;모든 파일 (*.*)",
        )
        if not file_path:
            return
        try:
            sid, _sdir, _meta = self.storage.import_audio_file(Path(file_path))
            settings = self._collect_settings()
            self.job_manager.enqueue("transcribe", sid, settings, label=f"파일 변환 ({Path(file_path).name})")
            self._refresh_session_list()
            if self._recorder is None:
                self._open_session(sid)
        except Exception as exc:
            QMessageBox.critical(self, "파일 가져오기 오류", str(exc))

    def _on_open_model_manager(self) -> None:
        if self._model_dialog is None:
            self._model_dialog = ModelManagerDialog(self)
        else:
            self._model_dialog.refresh()
        self._model_dialog.show()
        self._model_dialog.raise_()
        self._model_dialog.activateWindow()

    def _on_retranscribe(self) -> None:
        if not self._viewed_session_id:
            return
        settings = self._collect_settings()
        ok, msg = self.job_manager.enqueue(
            "transcribe",
            self._viewed_session_id,
            settings,
            label=f"다시 변환 ({self._viewed_session_id})",
        )
        if not ok:
            QMessageBox.information(self, "다시 변환", msg)
        self._refresh_session_list()
        self._sync_ui_states()

    def _on_translate_session(self) -> None:
        if not self._viewed_session_id:
            return
        settings = self._collect_settings()
        ok, msg = self.job_manager.enqueue(
            "translate",
            self._viewed_session_id,
            settings,
            label=f"번역 ({self._viewed_session_id})",
        )
        if not ok:
            QMessageBox.information(self, "번역", msg)
        self._refresh_session_list()
        self._sync_ui_states()

    def _on_rename_speakers(self) -> None:
        if not self._viewed_session_id or self._viewed_transcript_kind != "final" or not self._viewed_transcript_data:
            return
        seen: list[str] = []
        for seg in self._viewed_transcript_data.get("segments", []):
            spk = str(seg.get("speaker", "")).strip()
            if spk and spk not in seen:
                seen.append(spk)
        if not seen:
            QMessageBox.information(self, "화자 이름", "변경할 화자가 없습니다.")
            return

        current_names = dict(self._viewed_transcript_data.get("speaker_names", {}))
        dlg = SpeakerRenameDialog(seen, current_names, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            updated = self.storage.update_speaker_names(self._viewed_session_id, dlg.get_names())
            if updated is not None:
                self._viewed_transcript_data = updated
                self.transcript_table.set_transcript(
                    updated.get("segments", []),
                    updated.get("speaker_names", {}),
                )

    def _on_export(self) -> None:
        if not self._viewed_transcript_data:
            QMessageBox.information(self, "내보내기", "내보낼 대화 기록이 없습니다.")
            return
        exclude_ts = self.chk_exclude_time.isChecked()
        # 시간 제외가 켜져 있으면 SRT는 저장 형식 선택에서 제외 (명세서 10.2)
        if exclude_ts:
            filters = "텍스트 파일 (*.txt);;JSON 파일 (*.json)"
        else:
            filters = "텍스트 파일 (*.txt);;SRT 자막 (*.srt);;JSON 파일 (*.json)"

        default_name = f"{self._viewed_session_id or 'transcript'}.txt"
        dest, selected_filter = QFileDialog.getSaveFileName(self, "대화 기록 내보내기", default_name, filters)
        if not dest:
            return
        dest_path = Path(dest)
        ext = dest_path.suffix.lower()
        if not ext:
            if "srt" in selected_filter.lower():
                dest_path = dest_path.with_suffix(".srt")
            elif "json" in selected_filter.lower():
                dest_path = dest_path.with_suffix(".json")
            else:
                dest_path = dest_path.with_suffix(".txt")
            ext = dest_path.suffix.lower()

        try:
            if ext == ".srt":
                self.storage.export_srt(self._viewed_transcript_data, dest_path)
            elif ext == ".json":
                self.storage.export_json(self._viewed_transcript_data, dest_path, exclude_timestamps=exclude_ts)
            else:
                self.storage.export_txt(self._viewed_transcript_data, dest_path, exclude_timestamps=exclude_ts)
            QMessageBox.information(self, "내보내기 완료", f"저장했습니다:\n{dest_path}")
        except Exception as exc:
            QMessageBox.critical(self, "내보내기 오류", str(exc))

    def _on_cancel_job(self) -> None:
        if not self.job_manager.cancel_current():
            self.lbl_job_stage.setText("취소할 실행 중 작업 없음")

    # ------------------------------------------------------------------
    # 상태별 UI 활성/비활성 동기화 (명세서 5.3 표)
    # ------------------------------------------------------------------
    def _sync_ui_states(self) -> None:
        is_rec = self._recorder is not None
        in_trans = self._recording_transition
        has_job = self.job_manager.current_job() is not None
        any_job = self.job_manager.has_active_or_pending_jobs()
        viewed_busy = bool(self._viewed_session_id and self.job_manager.is_session_busy(self._viewed_session_id))

        # 녹음 시작 / 일시정지 / 종료 버튼
        self.btn_record.setEnabled((not is_rec) and (not in_trans))
        self.btn_pause.setEnabled(is_rec and (not in_trans))
        if not is_rec:
            self.btn_pause.setText("⏸ 일시정지")
        self.btn_stop.setEnabled(is_rec and (not in_trans))

        self.btn_record.setVisible(not is_rec)
        self.btn_pause.setVisible(is_rec)
        self.btn_stop.setVisible(is_rec)
        self.session_actions.setVisible(not is_rec and bool(self._viewed_session_id))

        # 녹음 진행 중 장치·설정 변경 비활성화
        editable = not is_rec
        for w in (
            self.cmb_input,
            self.cmb_mic,
            self.cmb_sys,
            self.btn_refresh_devices,
            self.chk_translate,
            self.cmb_language,
            self.chk_live,
            self.cmb_live_model,
            self.chk_transcribe_on_stop,
            self.cmb_final_model,
            self.cmb_speakers,
            self.cmb_stt_compute,
            self.cmb_diar_compute,
            self.cmb_trans_model,
        ):
            w.setEnabled(editable)
        self.cmb_live_interval.setEnabled(
            editable and (self.cmb_live_model.currentData() != "zipformer-ko")
        )

        # 녹음 진행 중 다른 기록 열기 비활성화
        self.session_list.setEnabled(not is_rec)

        # 모델 관리: 항상 열어 설치/상태 확인 가능 (내부 설치/삭제 버튼은 작업 중 비활성화)
        self.btn_prepare_models.setEnabled(True)

        # 백그라운드 작업 취소
        self.btn_cancel_job.setEnabled(has_job)

        # 선택한 세션 도구
        has_session = bool(self._viewed_session_id)
        can_act_session = has_session and (not is_rec) and (not viewed_busy)
        self.btn_retranscribe.setEnabled(can_act_session)
        self.btn_translate_session.setEnabled(can_act_session and self._viewed_transcript_data is not None)
        self.btn_rename_speakers.setEnabled(can_act_session and self._viewed_transcript_kind == "final")
        self.btn_export.setEnabled(self._viewed_transcript_data is not None)

    # ------------------------------------------------------------------
    # 앱 종료 처리 (명세서 11장, 시나리오 18)
    # ------------------------------------------------------------------
    def closeEvent(self, event: QCloseEvent) -> None:
        is_rec = self._recorder is not None
        has_jobs = self.job_manager.has_active_or_pending_jobs()
        if is_rec or has_jobs:
            reply = QMessageBox.question(
                self,
                "종료 확인",
                "진행 중인 녹음 또는 변환 작업이 있습니다.\n"
                "원본을 저장하고 진행 중인 작업을 취소한 뒤 종료하시겠습니까?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        if self._recorder is not None:
            try:
                duration, tracks = self._recorder.stop()
                if self._recording_session_id:
                    self.storage.update_session_status(
                        self._recording_session_id, "recorded", duration=duration, tracks=tracks
                    )
            except Exception:
                logger.exception("종료 중 녹음 마무리 오류")
            self._recorder = None

        for live_tr in list(self._live_transcribers.values()):
            live_tr.stop_async()
        self._live_transcribers.clear()

        self.job_manager.shutdown()
        event.accept()


def launch_gui() -> int:
    from PySide6.QtGui import QColor, QPalette

    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#0f1117"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#e6edf3"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#131720"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#171c28"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#e6edf3"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#1f2636"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#e6edf3"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#4f46e5"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#64748b"))
    app.setPalette(palette)

    win = VoiceWriterWindow()
    win.show()
    return app.exec()
