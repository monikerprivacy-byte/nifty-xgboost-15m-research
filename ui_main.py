"""
ui_main.py - Main PyQt6 Window Framework
Tab-based interface for Shaktimaan Trading Desk
"""

import sys
from pathlib import Path
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QLabel, QStatusBar, QMenuBar, QMenu, QMessageBox
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QAction
from loguru import logger

# Add parent directory to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import tab components with error handling
tabs_available = True
tab_import_errors = []

try:
    from components.data_center import DataCommandCenter
except ImportError as e:
    tabs_available = False
    tab_import_errors.append(f"data_center: {e}")

try:
    from components.training_lab import AITrainingLab
except ImportError as e:
    tabs_available = False
    tab_import_errors.append(f"training_lab: {e}")

try:
    from components.trading_desk import ProTradingDesk
except ImportError as e:
    tabs_available = False
    tab_import_errors.append(f"trading_desk: {e}")

try:
    from components.analytics import NexusAnalytics
except ImportError as e:
    tabs_available = False
    tab_import_errors.append(f"analytics: {e}")

if not tabs_available:
    logger.warning("⚠️ Some tab components could not be imported:")
    for error in tab_import_errors:
        logger.warning(f"  - {error}")


class MainWindow(QMainWindow):
    """Main application window with tab-based interface"""
    
    def __init__(self):
        super().__init__()
        try:
            self.init_ui()
            self.setup_timer()
            logger.info("✅ MainWindow initialized successfully")
        except Exception as e:
            logger.error(f"❌ MainWindow initialization failed: {e}")
            raise
    
    def init_ui(self):
        """Initialize UI components"""
        self.setWindowTitle("🎯 Project 214 - Shaktimaan Trading Desk")
        self.setGeometry(100, 100, 1400, 900)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Header
        try:
            header = self._create_header()
            main_layout.addWidget(header)
        except Exception as e:
            logger.error(f"❌ Header creation failed: {e}")
        
        # Tab widget
        self.tabs = QTabWidget()
        self.tabs.setTabPosition(QTabWidget.TabPosition.North)
        self.tabs.setMovable(False)
        
        # Add tabs with error handling
        self._load_tabs()
        
        main_layout.addWidget(self.tabs)
        
        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.update_status("🟢 System Ready")
        
        # Menu bar
        self._create_menu_bar()
    
    def _create_header(self) -> QWidget:
        """Create header with logo and title"""
        header = QWidget()
        header.setObjectName("header")
        header.setFixedHeight(80)
        header.setStyleSheet("""
            QWidget#header {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #0A0E27,
                    stop:1 #1E3A5F
                );
                border-bottom: 3px solid #00D9FF;
            }
        """)
        
        layout = QHBoxLayout(header)
        layout.setContentsMargins(20, 10, 20, 10)
        
        # Title section
        title_widget = QWidget()
        title_layout = QVBoxLayout(title_widget)
        title_layout.setSpacing(2)
        
        title = QLabel("🎯 SHAKTIMAAN TRADING DESK")
        title.setStyleSheet("""
            font-size: 24px;
            font-weight: bold;
            color: #00D9FF;
            font-family: 'Arial Black';
        """)
        
        subtitle = QLabel("Project 214 • Institutional-Grade AI Options Trading System")
        subtitle.setStyleSheet("""
            font-size: 12px;
            color: #8899AA;
            font-weight: normal;
        """)
        
        title_layout.addWidget(title)
        title_layout.addWidget(subtitle)
        
        layout.addWidget(title_widget)
        layout.addStretch()
        
        # Status indicators
        try:
            status_widget = self._create_status_indicators()
            layout.addWidget(status_widget)
        except Exception as e:
            logger.error(f"❌ Status indicators creation failed: {e}")
        
        return header
    
    def _create_status_indicators(self) -> QWidget:
        """Create system status indicators"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(2)
        
        # System status
        system_status = QLabel("🟢 System: Online")
        system_status.setStyleSheet("color: #00FF00; font-size: 11px;")
        
        # Database status
        try:
            db_path = PROJECT_ROOT / "data" / "nifty_options_master.duckdb"
            if db_path.exists():
                db_status = QLabel("💾 Database: Connected")
                db_status.setStyleSheet("color: #00D9FF; font-size: 11px;")
            else:
                db_status = QLabel("⚠️ Database: Not Found")
                db_status.setStyleSheet("color: #FFAA00; font-size: 11px;")
        except Exception:
            db_status = QLabel("❌ Database: Error")
            db_status.setStyleSheet("color: #FF4D4D; font-size: 11px;")
        
        # Model status
        try:
            model_path = PROJECT_ROOT / "models" / "best_model.pt"
            if model_path.exists():
                model_status = QLabel("✅ Model: Ready")
                model_status.setStyleSheet("color: #00FF00; font-size: 11px;")
            else:
                model_status = QLabel("⚠️ Model: Not Found")
                model_status.setStyleSheet("color: #FFAA00; font-size: 11px;")
        except Exception:
            model_status = QLabel("❌ Model: Error")
            model_status.setStyleSheet("color: #FF4D4D; font-size: 11px;")
        
        layout.addWidget(system_status)
        layout.addWidget(db_status)
        layout.addWidget(model_status)
        
        return widget
    
    def _load_tabs(self):
        """Load tab components with error handling"""
        if tabs_available:
            try:
                # Data Center tab
                try:
                    self.tab_data_center = DataCommandCenter()
                    self.tabs.addTab(self.tab_data_center, "📊 Data Command Center")
                except Exception as e:
                    logger.error(f"❌ Failed to load Data Center tab: {e}")
                    self._add_error_tab("Data Center", str(e))
                
                # Training Lab tab
                try:
                    self.tab_training = AITrainingLab()
                    self.tabs.addTab(self.tab_training, "🧠 AI Training Lab")
                except Exception as e:
                    logger.error(f"❌ Failed to load Training Lab tab: {e}")
                    self._add_error_tab("Training Lab", str(e))
                
                # Trading Desk tab
                try:
                    self.tab_trading = ProTradingDesk()
                    self.tabs.addTab(self.tab_trading, "📈 Pro-Trading Desk")
                except Exception as e:
                    logger.error(f"❌ Failed to load Trading Desk tab: {e}")
                    self._add_error_tab("Trading Desk", str(e))
                
                # Analytics tab
                try:
                    self.tab_analytics = NexusAnalytics()
                    self.tabs.addTab(self.tab_analytics, "🔬 Nexus Analytics")
                except Exception as e:
                    logger.error(f"❌ Failed to load Analytics tab: {e}")
                    self._add_error_tab("Analytics", str(e))
                
                if self.tabs.count() > 0:
                    logger.info(f"✅ Loaded {self.tabs.count()} tabs successfully")
                else:
                    self._add_placeholder_tab()
                    
            except Exception as e:
                logger.error(f"❌ Tab loading failed: {e}")
                self._add_placeholder_tab()
        else:
            self._add_placeholder_tab()
    
    def _add_error_tab(self, tab_name: str, error: str):
        """Add error placeholder for failed tab"""
        placeholder = QWidget()
        layout = QVBoxLayout(placeholder)
        
        label = QLabel(
            f"❌ {tab_name} failed to load\n\n"
            f"Error: {error}\n\n"
            f"Please check the logs for details."
        )
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet("font-size: 14px; color: #FF4D4D;")
        label.setWordWrap(True)
        
        layout.addWidget(label)
        
        self.tabs.addTab(placeholder, f"❌ {tab_name}")
    
    def _add_placeholder_tab(self):
        """Add placeholder tab if components not available"""
        placeholder = QWidget()
        layout = QVBoxLayout(placeholder)
        
        error_text = "⚠️ Tab components not found\n\n"
        error_text += "Please ensure the following files exist:\n"
        error_text += "• components/data_center.py\n"
        error_text += "• components/training_lab.py\n"
        error_text += "• components/trading_desk.py\n"
        error_text += "• components/analytics.py\n\n"
        
        if tab_import_errors:
            error_text += "Import errors:\n"
            for error in tab_import_errors[:5]:  # Show first 5 errors
                error_text += f"• {error}\n"
        
        label = QLabel(error_text)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet("font-size: 14px; color: #FFAA00;")
        label.setWordWrap(True)
        
        layout.addWidget(label)
        
        self.tabs.addTab(placeholder, "⚠️ Components Missing")
    
    def _create_menu_bar(self):
        """Create menu bar"""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        refresh_action = QAction("Refresh", self)
        refresh_action.setShortcut("F5")
        refresh_action.triggered.connect(self.refresh_all)
        file_menu.addAction(refresh_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # View menu
        view_menu = menubar.addMenu("&View")
        
        fullscreen_action = QAction("Toggle Fullscreen", self)
        fullscreen_action.setShortcut("F11")
        fullscreen_action.triggered.connect(self.toggle_fullscreen)
        view_menu.addAction(fullscreen_action)
        
        # Help menu
        help_menu = menubar.addMenu("&Help")
        
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
        
        doc_action = QAction("Documentation", self)
        doc_action.setShortcut("F1")
        doc_action.triggered.connect(self.show_documentation)
        help_menu.addAction(doc_action)
    
    def setup_timer(self):
        """Setup periodic updates"""
        self.timer = QTimer()
        self.timer.timeout.connect(self.periodic_update)
        self.timer.start(60000)  # Update every 60 seconds
    
    def periodic_update(self):
        """Periodic update function"""
        # Refresh status indicators
        try:
            self._create_status_indicators()
        except Exception as e:
            logger.error(f"❌ Periodic update failed: {e}")
    
    def update_status(self, message: str):
        """Update status bar message"""
        self.status_bar.showMessage(message)
        logger.info(f"Status: {message}")
    
    def refresh_all(self):
        """Refresh all components"""
        self.update_status("🔄 Refreshing all components...")
        logger.info("Refreshing all components")
        
        # Refresh each tab if it has a refresh method
        for i in range(self.tabs.count()):
            widget = self.tabs.widget(i)
            if hasattr(widget, 'refresh'):
                try:
                    widget.refresh()
                except Exception as e:
                    logger.error(f"Error refreshing tab {i}: {e}")
        
        self.update_status("✅ Refresh complete")
    
    def toggle_fullscreen(self):
        """Toggle fullscreen mode"""
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()
    
    def show_about(self):
        """Show about dialog"""
        QMessageBox.about(
            self,
            "About Shaktimaan Trading Desk",
            "<h2>🎯 Project 214 - Shaktimaan Trading Desk</h2>"
            "<p><b>Version:</b> 3.0 Production</p>"
            "<p><b>Purpose:</b> Institutional-Grade AI Options Trading System</p>"
            "<br>"
            "<p><b>Features:</b></p>"
            "<ul>"
            "<li>✅ NSE Options Data Processing</li>"
            "<li>✅ Tuesday 2025 Expiry Normalization</li>"
            "<li>✅ 40+ Technical Features (RSI, MACD, Ichimoku, etc.)</li>"
            "<li>✅ Multi-Output Transformer Model</li>"
            "<li>✅ Real-time Predictions & Trade Recommendations</li>"
            "<li>✅ Advanced Analytics & Visualizations</li>"
            "</ul>"
            "<br>"
            "<p><b>Tech Stack:</b></p>"
            "<p>PyQt6, PyTorch, Polars, DuckDB, Matplotlib</p>"
            "<br>"
            "<p><b>⚠️ Disclaimer:</b> For educational purposes only. "
            "Not financial advice. Trading involves risk.</p>"
        )
    
    def show_documentation(self):
        """Show documentation"""
        doc_path = PROJECT_ROOT / "COMPLETE_FIX_GUIDE.md"
        
        if doc_path.exists():
            import subprocess
            import platform
            
            try:
                if platform.system() == 'Darwin':  # macOS
                    subprocess.run(['open', str(doc_path)])
                elif platform.system() == 'Windows':
                    subprocess.run(['start', str(doc_path)], shell=True)
                else:  # Linux
                    subprocess.run(['xdg-open', str(doc_path)])
            except Exception as e:
                QMessageBox.information(
                    self,
                    "Documentation",
                    f"Documentation available at:\n{doc_path}\n\n"
                    f"Could not open automatically: {e}"
                )
        else:
            QMessageBox.warning(
                self,
                "Documentation Not Found",
                "Documentation file not found.\n\n"
                "Please ensure COMPLETE_FIX_GUIDE.md exists in the project root."
            )
    
    def closeEvent(self, event):
        """Handle window close event"""
        logger.info("👋 Application closing...")
        
        # Cleanup
        if hasattr(self, 'timer'):
            self.timer.stop()
        
        # Stop any running threads in tabs
        for i in range(self.tabs.count()):
            widget = self.tabs.widget(i)
            if hasattr(widget, 'cleanup'):
                try:
                    widget.cleanup()
                except Exception as e:
                    logger.error(f"Error cleaning up tab {i}: {e}")
        
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("Shaktimaan Trading Desk")
    app.setOrganizationName("Project 214")
    
    # Load theme if available
    theme_path = PROJECT_ROOT / "themes" / "dark_blue.qss"
    if theme_path.exists():
        try:
            with open(theme_path, "r") as f:
                app.setStyleSheet(f.read())
            logger.info("✅ Theme loaded")
        except Exception as e:
            logger.warning(f"⚠️ Could not load theme: {e}")
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())
