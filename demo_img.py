from ultralytics import YOLO

if __name__ == '__main__':
    # 1. 加载模型（如果本地没有 yolov8n.pt，程序会自动从官方服务器下载）
    model = YOLO("yolov8n.pt")

    # 2. 预测一张网络图片（也可以换成你本地的图片路径，如 "my_test.jpg"）
    # 这里我们使用官方自带的测试图
    results = model("https://ultralytics.com/images/bus.jpg")

    # 3. 展示检测结果
    results[0].show()

    # 4. 保存检测结果到本地（默认会保存在 runs/detect/predict 目录下）
    results[0].save("result_bus.jpg")
    print("图片检测完成，结果已保存！")