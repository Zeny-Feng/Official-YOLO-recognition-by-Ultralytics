import cv2
from ultralytics import YOLO

if __name__ == '__main__':
    # 1. 加载模型
    model = YOLO("yolov8n.pt")

    # 2. 打开摄像头（0 代表电脑自带的默认摄像头）
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("错误：无法打开摄像头。请检查摄像头是否被微信、QQ等其他软件占用。")
        exit()

    print("摄像头已启动，按 'ESC' 键退出程序...")

    while True:
        # 读取摄像头当前帧
        ret, frame = cap.read()
        if not ret:
            break

        # 将当前帧图像送入 YOLOv8 进行推理
        # stream=True 可以让内存更优化，流畅度更高
        results = model(frame, stream=True)

        # 渲染检测框到当前帧
        for result in results:
            annotated_frame = result.plot()

        # 在窗口中实时显示
        cv2.imshow("YOLOv8 Real-Time Detection", annotated_frame)

        # 每帧等待 1 毫秒，如果按下 ESC 键（ASCII 码为 27），则退出循环
        if cv2.waitKey(100) == 27:
            break

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()