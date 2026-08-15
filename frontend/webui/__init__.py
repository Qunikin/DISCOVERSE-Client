"""frontend.webui — WebUI 控制台: 三路相机 + 日志 + agent 输入。

依赖: fastapi / uvicorn (client-final 镜像已内置)。内嵌 client.py 进程运行,
不创建独立 rclpy 节点 (图像订阅复用 robot 节点, 零多线程风险)。
"""
