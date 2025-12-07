import sys
import argparse
import cv2
import os
import time
from ultralytics import YOLO
import torch
from PyQt5.QtWidgets import (QApplication, QMainWindow, QPushButton, QLabel,
                             QFileDialog, QVBoxLayout, QHBoxLayout, QWidget,
                             QTableWidget, QTableWidgetItem, QHeaderView, QTabWidget,
                             QGraphicsDropShadowEffect)
from PyQt5.QtGui import QPixmap, QImage, QColor, QFont, QIcon
from PyQt5.QtCore import Qt, QTimer, QSize, QPropertyAnimation, QEasingCurve

# 解析检测参数
parser = argparse.ArgumentParser()
parser.add_argument('--weights', default=r"runs/weights/5_rep_ssam_enwiou/weights/best.pt",
                    type=str, help='模型权重路径')
parser.add_argument('--conf_thre', type=float, default=0.3, help='置信度阈值')
parser.add_argument('--iou_thre', type=float, default=0.5, help='IoU阈值')
opt = parser.parse_args()

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# # 设置 Qt 平台插件的路径
os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = '/usr/lib/x86_64-linux-gnu/qt5/plugins/platforms'


class StyleSheet:
    MAIN_WINDOW = """
        QMainWindow {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                                      stop:0 #0f172a, stop:0.3 #1e293b, 
                                      stop:0.7 #334155, stop:1 #475569);
            color: #f8fafc;
            font-family: 'SF Pro Display', 'Segoe UI', 'Ubuntu', sans-serif;
        }
    """

    BUTTON = """
        QPushButton {
            background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                      stop:0 #3b82f6, stop:1 #1d4ed8);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 16px 32px;
            font-size: 14px;
            font-weight: 600;
            min-width: 160px;
            min-height: 48px;
            margin: 8px;
            letter-spacing: 0.5px;
        }
        QPushButton:hover {
            background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                      stop:0 #60a5fa, stop:1 #2563eb);
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(59, 130, 246, 0.4);
        }
        QPushButton:pressed {
            background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                      stop:0 #2563eb, stop:1 #1e40af);
            transform: translateY(0px);
        }
        QPushButton:disabled {
            background: #64748b;
            color: #94a3b8;
        }
    """

    BUTTON_DANGER = """
        QPushButton {
            background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                      stop:0 #ef4444, stop:1 #dc2626);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 16px 32px;
            font-size: 14px;
            font-weight: 600;
            min-width: 160px;
            min-height: 48px;
            margin: 8px;
            letter-spacing: 0.5px;
        }
        QPushButton:hover {
            background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                      stop:0 #f87171, stop:1 #e11d48);
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(239, 68, 68, 0.4);
        }
        QPushButton:pressed {
            background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                      stop:0 #dc2626, stop:1 #b91c1c);
            transform: translateY(0px);
        }
    """

    TABLE = """
        QTableWidget {
            background-color: rgba(255, 255, 255, 0.98);
            border-radius: 16px;
            padding: 16px;
            gridline-color: #e2e8f0;
            selection-background-color: #3b82f6;
            font-size: 13px;
            font-weight: 500;
            border: 1px solid rgba(226, 232, 240, 0.3);
        }
        QTableWidget::item {
            padding: 12px 16px;
            border-bottom: 1px solid #f1f5f9;
            border-right: none;
        }
        QTableWidget::item:selected {
            background-color: #3b82f6;
            color: white;
            border-radius: 8px;
        }
        QTableWidget::item:hover {
            background-color: #f8fafc;
        }
        QHeaderView::section {
            background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                      stop:0 #1e293b, stop:1 #334155);
            color: #f8fafc;
            padding: 16px;
            border: none;
            font-weight: 700;
            font-size: 14px;
            border-top-left-radius: 12px;
            border-top-right-radius: 12px;
        }
        QHeaderView::section:hover {
            background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                      stop:0 #334155, stop:1 #475569);
        }
        QHeaderView::section:first {
            border-top-left-radius: 12px;
        }
        QHeaderView::section:last {
            border-top-right-radius: 12px;
        }
    """

    LABEL = """
        QLabel {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                                      stop:0 rgba(255, 255, 255, 0.95), 
                                      stop:1 rgba(248, 250, 252, 0.95));
            border-radius: 16px;
            padding: 24px;
            color: #1e293b;
            font-size: 15px;
            font-weight: 500;
            border: 2px solid rgba(59, 130, 246, 0.2);
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
        }
    """

    TAB_WIDGET = """
        QTabWidget::pane {
            border: 2px solid rgba(59, 130, 246, 0.2);
            border-radius: 16px;
            background-color: rgba(255, 255, 255, 0.05);
            margin-top: 8px;
        }
        QTabBar::tab {
            background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                      stop:0 rgba(30, 41, 59, 0.8), 
                                      stop:1 rgba(51, 65, 85, 0.8));
            color: #cbd5e1;
            padding: 14px 28px;
            margin-right: 4px;
            border-top-left-radius: 12px;
            border-top-right-radius: 12px;
            font-weight: 600;
            font-size: 13px;
            min-width: 120px;
        }
        QTabBar::tab:selected {
            background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                      stop:0 #3b82f6, stop:1 #1d4ed8);
            color: white;
            border-bottom: 3px solid #60a5fa;
        }
        QTabBar::tab:hover:!selected {
            background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                      stop:0 rgba(59, 130, 246, 0.6), 
                                      stop:1 rgba(29, 78, 216, 0.6));
            color: #f8fafc;
        }
    """

    CONTROL_PANEL = """
        QWidget {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                                      stop:0 rgba(255, 255, 255, 0.08), 
                                      stop:1 rgba(255, 255, 255, 0.04));
            border-radius: 20px;
            margin: 12px;
            border: 1px solid rgba(255, 255, 255, 0.15);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
        }
    """

    STATUS_BAR = """
        QStatusBar {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                      stop:0 rgba(15, 23, 42, 0.9), 
                                      stop:1 rgba(30, 41, 59, 0.9));
            color: #cbd5e1;
            border-top: 2px solid rgba(59, 130, 246, 0.3);
            padding: 8px 16px;
            font-size: 12px;
            font-weight: 500;
        }
    """

    TITLE_LABEL = """
        QLabel {
            color: #f8fafc;
            font-size: 20px;
            font-weight: 700;
            padding: 20px;
            background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                                      stop:0 rgba(59, 130, 246, 0.15), 
                                      stop:1 rgba(29, 78, 216, 0.15));
            border-radius: 12px;
            margin-bottom: 16px;
            border: 1px solid rgba(59, 130, 246, 0.3);
        }
    """

    INFO_LABEL = """
        QLabel {
            color: rgba(203, 213, 225, 0.9);
            font-size: 12px;
            font-weight: 500;
            padding: 16px;
            background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                                      stop:0 rgba(15, 23, 42, 0.4), 
                                      stop:1 rgba(30, 41, 59, 0.4));
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            line-height: 1.6;
        }
    """


def get_color(idx):
    colors = [
        QColor(231, 76, 60),  # 红色
        QColor(46, 204, 113),  # 绿色
        QColor(52, 152, 219),  # 蓝色
        QColor(155, 89, 182),  # 紫色
        QColor(241, 196, 15)  # 黄色
    ]
    return colors[idx % len(colors)]


class Detector(object):
    def __init__(self, weight_path, conf_threshold=0.5, iou_threshold=0.5):
        self.model = YOLO(weight_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.names = self.model.names
        print(self.names)
    def detect_image(self, img_bgr):
        results = self.model(img_bgr, verbose=True,
                             conf=self.conf_threshold,
                             iou=self.iou_threshold,
                             device=device)

        detection_data = []
        bboxes = results[0].boxes
        for idx in range(len(bboxes.cls)):
            cls_id = int(bboxes.cls[idx])
            conf = float(bboxes.conf[idx])
            box = bboxes.xyxy[idx].cpu().numpy().astype('uint32')
            label = self.names[cls_id]
            detection_data.append((label, conf, box))

            # 绘制检测框
            xmin, ymin, xmax, ymax = box
            color = get_color(cls_id)
            cv2.rectangle(img_bgr, (xmin, ymin), (xmax, ymax),
                          (color.blue(), color.green(), color.red()), 2)
            cv2.putText(img_bgr, f'{label} {conf:.2f}', (xmin, ymin - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (color.blue(), color.green(), color.red()), 2)
        return img_bgr, detection_data


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🔍 智能目标检测系统 - YOLO Detection")
        self.setMinimumSize(1400, 800)
        # self.setWindowIcon(QIcon("icon.png"))  # 请准备图标文件
        self.setStyleSheet(StyleSheet.MAIN_WINDOW)

        # 初始化检测器
        self.detector = Detector(opt.weights, opt.conf_thre, opt.iou_thre)
        self.detection_history = []
        self.class_counts = {}

        # 新增定时器和摄像头相关属性
        self.video_timer = QTimer()  # 视频定时器
        self.camera_timer = QTimer()  # 摄像头定时器
        self.cap = None  # 视频捕捉对象

        # 创建状态栏
        self.create_status_bar()
        
        # 创建主界面组件
        self.create_controls()
        self.create_layout()
        self.create_connections()

    def create_status_bar(self):
        """创建状态栏"""
        self.status_bar = self.statusBar()
        self.status_bar.setStyleSheet(StyleSheet.STATUS_BAR)
        self.status_bar.showMessage("🚀 系统已就绪，请选择检测模式")

    def create_controls(self):
        # 控制按钮 - 使用更好的图标和文字
        self.btn_image = QPushButton("📷 图片检测")
        self.btn_video = QPushButton("🎬 视频检测")
        self.btn_camera = QPushButton("📹 实时摄像")
        self.btn_export = QPushButton("📤 导出记录")

        # 为按钮添加阴影效果
        for btn in [self.btn_image, self.btn_video, self.btn_camera, self.btn_export]:
            btn.setStyleSheet(StyleSheet.BUTTON)
            btn.setCursor(Qt.PointingHandCursor)
            
            # 添加阴影效果
            shadow = QGraphicsDropShadowEffect()
            shadow.setBlurRadius(15)
            shadow.setColor(QColor(0, 0, 0, 80))
            shadow.setOffset(0, 4)
            btn.setGraphicsEffect(shadow)

        # 图像显示区域
        self.image_label = QLabel("🖼️ 检测结果将在此显示\n\n点击左侧按钮开始检测")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet(StyleSheet.LABEL)
        self.image_label.setMinimumSize(600, 400)
        
        # 为图像标签添加阴影
        image_shadow = QGraphicsDropShadowEffect()
        image_shadow.setBlurRadius(20)
        image_shadow.setColor(QColor(0, 0, 0, 60))
        image_shadow.setOffset(0, 8)
        self.image_label.setGraphicsEffect(image_shadow)

        # 检测统计表格
        self.stats_table = QTableWidget()
        self.stats_table.setColumnCount(2)
        self.stats_table.setHorizontalHeaderLabels(["🏷️ 检测类别", "📊 数量统计"])
        self.stats_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.stats_table.setStyleSheet(StyleSheet.TABLE)
        self.stats_table.setAlternatingRowColors(True)
        
        # 为表格添加阴影
        stats_shadow = QGraphicsDropShadowEffect()
        stats_shadow.setBlurRadius(15)
        stats_shadow.setColor(QColor(0, 0, 0, 40))
        stats_shadow.setOffset(0, 6)
        self.stats_table.setGraphicsEffect(stats_shadow)

        # 检测记录表格
        self.history_table = QTableWidget()
        self.history_table.setColumnCount(5)
        self.history_table.setHorizontalHeaderLabels(["⏰ 检测时间", "🔧 检测类型", "🏷️ 目标类别", "🎯 置信度", "📍 位置坐标"])
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.history_table.setStyleSheet(StyleSheet.TABLE)
        self.history_table.setAlternatingRowColors(True)
        
        # 为表格添加阴影
        history_shadow = QGraphicsDropShadowEffect()
        history_shadow.setBlurRadius(15)
        history_shadow.setColor(QColor(0, 0, 0, 40))
        history_shadow.setOffset(0, 6)
        self.history_table.setGraphicsEffect(history_shadow)

    def create_layout(self):
        # 左侧控制面板
        control_layout = QVBoxLayout()
        
        # 添加标题
        title_label = QLabel("🎛️ 控制面板")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet(StyleSheet.TITLE_LABEL)
        
        control_layout.addWidget(title_label)
        control_layout.addWidget(self.btn_image)
        control_layout.addWidget(self.btn_video)
        control_layout.addWidget(self.btn_camera)
        control_layout.addWidget(self.btn_export)
        control_layout.addStretch()
        
        # 添加系统信息
        info_label = QLabel(f"🔧 模型: {opt.weights.split('/')[-1]}\n"
                           f"📊 置信度: {opt.conf_thre}\n"
                           f"🎯 IoU阈值: {opt.iou_thre}\n"
                           f"⚡ 设备: {device}")
        info_label.setStyleSheet(StyleSheet.INFO_LABEL)
        control_layout.addWidget(info_label)

        control_panel = QWidget()
        control_panel.setFixedWidth(280)
        control_panel.setLayout(control_layout)
        control_panel.setStyleSheet(StyleSheet.CONTROL_PANEL)

        # 右侧主区域
        tab_widget = QTabWidget()
        tab_widget.setStyleSheet(StyleSheet.TAB_WIDGET)

        # 统计面板
        stats_tab = QWidget()
        stats_layout = QVBoxLayout()
        stats_layout.setContentsMargins(20, 20, 20, 20)
        stats_layout.addWidget(self.stats_table)
        stats_tab.setLayout(stats_layout)

        # 历史记录面板
        history_tab = QWidget()
        history_layout = QVBoxLayout()
        history_layout.setContentsMargins(20, 20, 20, 20)
        history_layout.addWidget(self.history_table)
        history_tab.setLayout(history_layout)

        # 实时检测面板
        detection_tab = QWidget()
        detection_layout = QVBoxLayout()
        detection_layout.setContentsMargins(20, 20, 20, 20)
        detection_layout.addWidget(self.image_label)
        detection_tab.setLayout(detection_layout)

        tab_widget.addTab(detection_tab, "🔍 实时检测")
        tab_widget.addTab(stats_tab, "📊 统计信息")
        tab_widget.addTab(history_tab, "📝 检测记录")

        # 主布局
        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(20)
        main_layout.addWidget(control_panel)
        main_layout.addWidget(tab_widget, 1)  # 给tab_widget更大的比例

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

    def create_connections(self):
        self.btn_image.clicked.connect(self.open_image)
        self.btn_video.clicked.connect(self.toggle_video)
        self.btn_camera.clicked.connect(self.toggle_camera)
        self.btn_export.clicked.connect(self.export_records)
        self.video_timer.timeout.connect(self.process_video)  # 视频定时器连接
        self.camera_timer.timeout.connect(self.process_camera)  # 摄像头定时器连接

    def open_image(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "图片文件 (*.jpg *.png *.jpeg *.bmp)")
        if file_name:
            self.status_bar.showMessage(f"📷 正在检测图片: {file_name.split('/')[-1]}...")
            img_bgr = cv2.imread(file_name)
            img_bgr, detections = self.detector.detect_image(img_bgr)
            self.update_ui(img_bgr, detections, "图片检测")
            self.status_bar.showMessage(f"✅ 图片检测完成，发现 {len(detections)} 个目标")

    def toggle_video(self):
        if self.video_timer.isActive():
            self.video_timer.stop()
            self.btn_video.setText("🎬 视频检测")
            self.btn_video.setStyleSheet(StyleSheet.BUTTON)
            self.status_bar.showMessage("⏹️ 视频检测已停止")
            if self.cap: self.cap.release()
        else:
            file_name, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "视频文件 (*.mp4 *.avi *.mov *.mkv)")
            if file_name:
                self.cap = cv2.VideoCapture(file_name)
                self.video_timer.start(30)
                self.btn_video.setText("⏹️ 停止检测")
                self.btn_video.setStyleSheet(StyleSheet.BUTTON_DANGER)
                self.status_bar.showMessage(f"🎬 正在检测视频: {file_name.split('/')[-1]}")

    def toggle_camera(self):
        if self.camera_timer.isActive():
            self.camera_timer.stop()
            self.btn_camera.setText("📹 实时摄像")
            self.btn_camera.setStyleSheet(StyleSheet.BUTTON)
            self.status_bar.showMessage("⏹️ 摄像头检测已停止")
            if self.cap: self.cap.release()
        else:
            self.cap = cv2.VideoCapture(0)
            if self.cap.isOpened():
                self.camera_timer.start(30)
                self.btn_camera.setText("⏹️ 停止摄像头")
                self.btn_camera.setStyleSheet(StyleSheet.BUTTON_DANGER)
                self.status_bar.showMessage("📹 实时摄像头检测中...")
            else:
                self.status_bar.showMessage("❌ 无法打开摄像头设备")

    def process_video(self):
        ret, frame = self.cap.read()
        if ret:
            frame, detections = self.detector.detect_image(frame)
            self.update_ui(frame, detections, "视频检测")
            if detections:
                self.status_bar.showMessage(f"🎬 视频检测中... 当前帧发现 {len(detections)} 个目标")
        else:
            self.toggle_video()  # 视频结束，停止检测

    def process_camera(self):
        ret, frame = self.cap.read()
        if ret:
            frame, detections = self.detector.detect_image(frame)
            self.update_ui(frame, detections, "摄像头检测")
            if detections:
                self.status_bar.showMessage(f"📹 实时检测中... 发现 {len(detections)} 个目标")

    def update_ui(self, frame, detections, detect_type):
        # 更新图像显示
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w
        qt_img = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # 自适应缩放图像
        label_size = self.image_label.size()
        scaled_pixmap = QPixmap.fromImage(qt_img).scaled(
            label_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled_pixmap)

        # 更新统计信息
        self.update_stats(detections)

        # 添加检测记录
        self.update_history(detections, detect_type)

    def update_stats(self, detections):
        self.class_counts.clear()
        for detection in detections:
            label = detection[0]
            self.class_counts[label] = self.class_counts.get(label, 0) + 1

        self.stats_table.setRowCount(len(self.class_counts))
        for row, (label, count) in enumerate(self.class_counts.items()):
            # 添加彩色标识
            label_item = QTableWidgetItem(f"  {label}")
            count_item = QTableWidgetItem(str(count))
            
            # 设置行颜色 - 使用更柔和的颜色
            color = get_color(row)
            label_item.setBackground(color.lighter(190))
            count_item.setBackground(color.lighter(190))
            
            # 设置字体样式
            font = QFont()
            font.setWeight(QFont.Medium)
            label_item.setFont(font)
            count_item.setFont(font)
            
            self.stats_table.setItem(row, 0, label_item)
            self.stats_table.setItem(row, 1, count_item)

    def update_history(self, detections, detect_type):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        for detection in detections:
            label, conf, box = detection
            position = f"({box[0]},{box[1]})-({box[2]},{box[3]})"

            row = self.history_table.rowCount()
            self.history_table.insertRow(row)

            # 创建带颜色的表格项
            time_item = QTableWidgetItem(timestamp)
            type_item = QTableWidgetItem(detect_type)
            label_item = QTableWidgetItem(label)
            conf_item = QTableWidgetItem(f"{conf:.3f}")
            pos_item = QTableWidgetItem(position)
            
            # 根据置信度设置颜色 - 使用更现代的颜色
            if conf > 0.8:
                conf_color = QColor(34, 197, 94)  # 现代绿色 - 高置信度
            elif conf > 0.6:
                conf_color = QColor(245, 158, 11)  # 现代琥珀色 - 中等置信度
            else:
                conf_color = QColor(239, 68, 68)   # 现代红色 - 低置信度
            
            conf_item.setBackground(conf_color.lighter(170))
            
            # 设置字体样式
            font = QFont()
            font.setWeight(QFont.Medium)
            for item in [time_item, type_item, label_item, conf_item, pos_item]:
                item.setFont(font)

            self.history_table.setItem(row, 0, time_item)
            self.history_table.setItem(row, 1, type_item)
            self.history_table.setItem(row, 2, label_item)
            self.history_table.setItem(row, 3, conf_item)
            self.history_table.setItem(row, 4, pos_item)
            
            # 滚动到最新记录
            self.history_table.scrollToBottom()

    def export_records(self):
        if self.history_table.rowCount() == 0:
            self.status_bar.showMessage("❌ 没有检测记录可以导出")
            return
            
        file_name, _ = QFileDialog.getSaveFileName(self, "导出检测记录", 
                                                  f"detection_records_{time.strftime('%Y%m%d_%H%M%S')}.csv", 
                                                  "CSV文件 (*.csv)")
        if file_name:
            try:
                with open(file_name, 'w', encoding='utf-8') as f:
                    f.write("检测时间,检测类型,目标类别,置信度,位置坐标\n")
                    for row in range(self.history_table.rowCount()):
                        items = [self.history_table.item(row, col).text()
                                for col in range(self.history_table.columnCount())]
                        f.write(",".join(items) + "\n")
                self.status_bar.showMessage(f"✅ 检测记录已导出到: {file_name.split('/')[-1]}")
            except Exception as e:
                self.status_bar.showMessage(f"❌ 导出失败: {str(e)}")

    def closeEvent(self, event):
        if self.cap: 
            self.cap.release()
        if self.video_timer.isActive():
            self.video_timer.stop()
        if self.camera_timer.isActive():
            self.camera_timer.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # 设置更现代的字体
    try:
        app.setFont(QFont("Segoe UI", 10))  # Windows现代字体
    except:
        try:
            app.setFont(QFont("SF Pro Display", 10))  # macOS现代字体
        except:
            app.setFont(QFont("Ubuntu", 10))  # Linux现代字体
    
    # 设置应用程序图标和名称
    app.setApplicationName("YOLO智能检测系统")
    app.setApplicationVersion("2.0")
    app.setOrganizationName("AI Detection Lab")
    
    window = MainWindow()
    window.show()
    
    # 设置窗口居中显示
    desktop = app.desktop()
    x = (desktop.width() - window.width()) // 2
    y = (desktop.height() - window.height()) // 2
    window.move(x, y)
    
    sys.exit(app.exec_())
