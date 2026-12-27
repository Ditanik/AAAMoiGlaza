def stylesheet(dark=False, large=False):
    if dark:
        bg, side, surface, text, muted, line, accent, hover, soft = (
            "#121d24", "#182830", "#1b2b34", "#e7f2ef", "#a9bfbd", "#375057", "#91e1c4", "#304951", "#284039",
        )
    else:
        bg, side, surface, text, muted, line, accent, hover, soft = (
            "#f4f8f6", "#e8f0ed", "#ffffff", "#17312f", "#465f5c", "#c5d5d0", "#176349", "#e2f1e9", "#d9eee4",
        )
    size = 17 if large else 14
    return f"""
        QWidget {{ font-family: "Segoe UI", "Noto Sans", sans-serif; font-size: {size}px; color: {text}; }}
        QMainWindow, QWidget#content, QDialog, QScrollArea#pageScroll, QScrollArea#pageScroll > QWidget > QWidget {{
            background: {bg}; }}
        QWidget#navigation {{ background: {side}; border-right: 1px solid {line}; }}
        QLabel#brand {{ font-size: 19px; font-weight: 700; }}
        QLabel#hero {{ font-size: {36 if large else 32}px; font-weight: 700; }}
        QLabel#sectionTitle {{ font-size: 21px; font-weight: 650; }}
        QLabel#description, QLabel#small {{ color: {muted}; }}
        QLabel#small {{ font-size: {15 if large else 12}px; }}
        QLabel#status {{ background: {soft}; color: {accent}; border-radius: 12px; padding: 8px 13px; font-weight: 650; }}
        QFrame#card {{ background: {surface}; border: 1px solid {line}; border-radius: 15px; }}
        QLabel#preview {{ background: #101c29; color: #d3ebe6; border-radius: 13px; }}
        QPushButton, QComboBox, QSpinBox {{ background: {surface}; border: 1px solid {line}; border-radius: 9px;
            min-height: 36px; padding: 2px 12px; }}
        QPushButton:hover, QComboBox:hover {{ background: {hover}; border-color: {accent}; }}
        QPushButton:focus, QComboBox:focus, QSpinBox:focus, QCheckBox:focus {{ border: 2px solid {accent}; }}
        QPushButton:disabled {{ color: {muted}; background: {bg}; border-color: {line}; }}
        QPushButton#primary {{ background: {accent}; color: {"#142821" if dark else "white"}; font-weight: 700; }}
        QPushButton#navButton {{ text-align: left; background: transparent; border: 1px solid transparent;
            min-height: 41px; padding-left: 13px; }}
        QPushButton#navButton:hover, QPushButton#navButton:checked {{ background: {soft}; color: {accent}; }}
        QPushButton#navButton:focus {{ border-color: {accent}; }}
        QPushButton#windowControl {{ min-height: 28px; font-size: {size}px; padding: 1px 9px; }}
        QPushButton#typingMode, QPushButton#typingControl {{ padding: 2px 6px; }}
        QPushButton#typingMode:checked {{ background: {soft}; color: {accent}; border-color: {accent}; font-weight: 650; }}
        QPushButton#keyButton {{ font-size: {23 if large else 19}px; font-weight: 650; padding: 1px 3px; }}
        QPushButton#keyButton[compactText="true"] {{ font-size: {17 if large else 14}px; }}
        QPlainTextEdit#typingDraft {{ font-size: {25 if large else 21}px; }}
        QPlainTextEdit, QTextEdit, QLineEdit, QComboBox QAbstractItemView {{
            background: {surface}; color: {text}; border: 1px solid {line};
            border-radius: 9px; padding: 8px; selection-background-color: {soft}; selection-color: {text}; }}
        QPushButton[gazeState="hover"], QPushButton[gazeHover="true"], QPushButton[gaze="true"] {{
            background: {soft}; border-color: {accent}; }}
        QTabWidget#researchTabs::pane {{ border: 0; background: transparent; }}
        QTabBar#researchTabBar::tab {{ background: {side}; color: {text}; border: 1px solid {line};
            border-top-left-radius: 8px; border-top-right-radius: 8px; padding: 6px 10px; margin-right: 3px; }}
        QTabBar#researchTabBar::tab:selected {{ background: {soft}; color: {accent}; border-color: {line}; }}
        QTabBar#researchTabBar::tab:hover {{ background: {hover}; color: {accent}; }}
        QTableWidget#researchTable {{ background: {surface}; color: {text}; alternate-background-color: {bg};
            border: 1px solid {line}; border-radius: 9px; }}
        QTableWidget#researchTable QHeaderView::section {{ background: {side}; color: {text}; border: 0;
            border-bottom: 1px solid {line}; padding: 6px; }}
        QProgressBar {{ background: {side}; border: 0; border-radius: 4px; max-height: 7px; }}
        QProgressBar::chunk {{ background: {accent}; border-radius: 4px; }}
        QSplitter::handle {{ background: {line}; }}
    """
