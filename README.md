[README_UBUNTU_MOVEIT.md](https://github.com/user-attachments/files/36011776/README_UBUNTU_MOVEIT.md)
# UR3e + SUSGrip Active NBV v2 + Conditional VLM + 6-DoF Tilted Manipulation (ROS 2 & MoveIt 2)

Triển khai pipeline nhận thức chủ động đa góc nhìn (**Adaptive Two-Tier CAL-NBV v2**) kết hợp suy luận **Conditional VLM (Qwen2.5-VL 7B + KnowNo + ECoT)** và lập kế hoạch gắp nghiêng **6-DoF Tilted GraspNet** từ mô phỏng **RViz/MoveIt 2** lên robot **UR3e + SUSGrip** thực tế trên **Ubuntu 22.04 (Fresh Start)**.

---

## 1. Danh sách file cần đẩy lên GitHub

Tổng dung lượng chỉ **~45 MB** (tất cả file đều `< 100 MB`, đẩy thẳng lên GitHub không cần Git LFS).

```text
ur3e-active-nbv-vlm/
├── README.md                          # Đổi tên từ README_UBUNTU_MOVEIT.md
├── .gitignore
├── requirements_ubuntu.txt            # Danh sách thư viện Python
├── core/                              # Lõi thuật toán (không phụ thuộc PyBullet)
│   ├── unified_nbv_planner.py         # Base NBV Planner
│   ├── unified_nbv_planner_v2.py      # Adaptive 4-Coarse + 3-Refinement NBV v2
│   ├── voxel_grid_nbv.py              # 3D Voxel Grid + Raycasting
│   ├── unified_vlm_reasoner.py        # Qwen2.5-VL + KnowNo + ECoT + 3D Scene Graph
│   ├── tilted_6dof_grasp_planner.py   # 6-DoF Tilted Grasp + Yaw sweep + Camera Collision
│   ├── graspnet_policy_adapter.py     # 6-DoF Antipodal Grasp Adapter
│   ├── ycb_objects.py                 # Affordance grasp geometry
│   └── benchmark_profiler.py          # Bộ đo latency (được unified_vlm_reasoner import)
├── weights/
│   └── yoloe-26s-seg.pt               # Trọng số YOLOE open-vocabulary (~30 MB)
└── robot_description/
    ├── ur3e_susgrip2f.urdf            # Tham chiếu offset tool0 -> susgrip & camera (-10.7 cm)
    └── susgrip_2f_description/        # Package URDF + mesh STL của ngón kẹp SUSGrip (~13.7 MB)
```

> **KHÔNG đẩy lên GitHub:** `log(*.txt)`, `*.pdf`, `*.png`, `*.drawio`, `tinyvla_*.pt` (>280 MB), `yolov8*.pt`, `yoloe-v8*.pt`, `yoloe-11m*.pt`, `checkpoints/`, `runs/`, `segment-anything-2/`, `__pycache__/`, `VLA/`.

### Cách gom file & push lên GitHub từ Windows (PowerShell)

```powershell
# 1. Tạo thư mục repo sạch trên Desktop
$dst = "C:\Users\admin\Desktop\ur3e-active-nbv-vlm"
$src = "C:\Users\admin\Desktop\robosuite"
New-Item -ItemType Directory -Force -Path "$dst\core", "$dst\weights", "$dst\robot_description" | Out-Null

# 2. Copy các file lõi
@(
  "unified_nbv_planner.py",
  "unified_nbv_planner_v2.py",
  "voxel_grid_nbv.py",
  "unified_vlm_reasoner.py",
  "tilted_6dof_grasp_planner.py",
  "graspnet_policy_adapter.py",
  "ycb_objects.py",
  "benchmark_profiler.py"
) | ForEach-Object { Copy-Item "$src\$_" "$dst\core\" }

Copy-Item "$src\yoloe-26s-seg.pt" "$dst\weights\"
Copy-Item "$src\ur3e_susgrip2f.urdf" "$dst\robot_description\"
Copy-Item "$src\susgrip_2f_description" "$dst\robot_description\susgrip_2f_description" -Recurse -Force
Copy-Item "$src\README_UBUNTU_MOVEIT.md" "$dst\README.md"

# 3. Tạo .gitignore & push lên GitHub
Set-Content "$dst\.gitignore" "__pycache__/`n*.pyc`nlog(*.txt)`n*.log`nbuild/`ninstall/`nlog/`n"
cd $dst
git init
git add .
git commit -m "Initial commit: UR3e Active NBV v2 + Conditional VLM + 6-DoF Tilted core"
git branch -M main
git remote add origin https://github.com/<USERNAME>/<REPO_NAME>.git
git push -u origin main
```

---

## 2. Cài đặt trên Ubuntu 22.04 (Fresh Start)

### Bước 1: Cài ROS 2 Humble, UR3e Driver, MoveIt 2 & RealSense
```bash
# Thêm nguồn ROS 2 Humble (nếu máy chưa có ROS 2)
sudo apt update && sudo apt install -y software-properties-common curl git
sudo add-apt-repository universe -y
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
  http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

# Cài ROS 2 + MoveIt 2 + UR3e + RealSense
sudo apt update && sudo apt install -y \
  ros-humble-desktop \
  ros-humble-moveit \
  ros-humble-ur-robot-driver \
  ros-humble-ur-moveit-config \
  ros-humble-ur-description \
  ros-humble-realsense2-camera \
  ros-humble-cv-bridge \
  ros-humble-tf2-ros \
  python3-colcon-common-extensions python3-pip

echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

### Bước 2: Clone repo & cài thư viện Python
```bash
mkdir -p ~/ur3e_nbv_ws/src
cd ~/ur3e_nbv_ws/src
git clone https://github.com/<USERNAME>/<REPO_NAME>.git ur3e_active_nbv

# (Tuỳ chọn) Cài pymoveit2 để điều khiển MoveIt 2 dễ dàng từ Python
git clone https://github.com/AndrejOrsula/pymoveit2.git

# Cài thư viện Python cho YOLOE, 3D Voxel và xử lý ảnh
pip3 install --upgrade pip
pip3 install ultralytics opencv-python numpy scipy open3d
```

### Bước 3: Cài Ollama & tải mô hình VLM (`qwen2.5vl:7b`)
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5vl:7b

# Kiểm tra Ollama đang chạy tại http://127.0.0.1:11434
curl http://127.0.0.1:11434/api/tags
```

### Bước 4: Build ROS 2 Workspace
```bash
cd ~/ur3e_nbv_ws
colcon build --symlink-install
echo "source ~/ur3e_nbv_ws/install/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

---

## 3. Chạy Mô phỏng RViz → Robot UR3e thật

### Chế độ A: Mô phỏng & kiểm thử quỹ đạo trên RViz (chưa cần robot thật)
Mở 2 terminal:

```bash
# Terminal 1: Khởi chạy UR3e fake hardware
ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur3e \
  robot_ip:=yyy.yyy.yyy.yyy \
  use_fake_hardware:=true \
  launch_rviz:=false
```

```bash
# Terminal 2: Mở MoveIt 2 + giao diện 3D RViz
ros2 launch ur_moveit_config ur_moveit.launch.py \
  ur_type:=ur3e \
  launch_rviz:=true
```

### Chế độ B: Chuyển sang Robot UR3e thật *(không đổi code thuật toán)*
Trên Teach Pendant UR3e, đảm bảo chương trình **External Control** đang chạy và IP máy Ubuntu khớp mạng LAN với UR3e (ví dụ UR3e `192.168.1.102`):

```bash
# Terminal 1: Kết nối UR3e thật
ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur3e \
  robot_ip:=192.168.1.102 \
  use_fake_hardware:=false \
  launch_rviz:=false

# Terminal 2: Camera Eye-in-Hand RealSense (Depth căn chỉnh khớp RGB)
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true

# Terminal 3: Publish TF Hand-Eye Calibration (tool0 -> camera_link)
ros2 run tf2_ros static_transform_publisher \
  0.0 -0.107 0.045 0.0 0.0 0.0 tool0 camera_link

# Terminal 4: Mở MoveIt 2 + RViz
ros2 launch ur_moveit_config ur_moveit.launch.py \
  ur_type:=ur3e \
  launch_rviz:=true
```

---

## 4. Mapping giao diện khi viết Node cầu nối ROS 2

Toàn bộ não thuật toán trong `core/` giữ nguyên; node ROS 2 (`active_nbv_moveit_node.py`) chỉ cần nối 3 điểm:

| Lớp | Input / Output trong `core/` | Kết nối ROS 2 + MoveIt 2 |
|---|---|---|
| **Perception** | `rgb_bgr`, `depth_m`, `T_base_cam` | Subscribe `/camera/color/image_raw`, `/camera/aligned_depth_to_color/image_raw` + `tf2_ros` (`base_link` → `camera_color_optical_frame`) |
| **Motion (NBV & 6-DoF Grasp)** | Joint angles `OVERVIEW_JOINTS_DEG = [-31,-90,31,-49,-90,-121]°` & 6-DoF `Pose` | Gửi qua `pymoveit2` (`MoveIt2.move_to_configuration` / `move_to_pose` với `cartesian=True`) |
| **Gripper SUSGrip** | Độ mở `u_open` / `u_close` + kiểm tra tiếp xúc 2 ngón | Gửi lệnh mở/đóng qua driver SUSGrip (Serial/Modbus/ROS 2 service) + đọc feedback dòng/vị trí cho `Tactile Recovery` |

---

## 5. Checklist an toàn trước khi bấm chạy trên UR3e thật
- [ ] **Hand-Eye Calibration:** Đo lại chính xác ma trận `tool0 -> camera_color_optical_frame` bằng `easy_handeye2` (sai số `< 3 mm`).
- [ ] **Planning Scene:** Thêm hộp va chạm (`CollisionObject`) cho mặt bàn (`TABLE_Z`) và khung giá đỡ camera `-10.7 cm` trên `tool0` trong MoveIt 2.
- [ ] **Giới hạn tốc độ:** Đặt `max_velocity_scaling_factor = 0.15` và `max_acceleration_scaling_factor = 0.15` trong các lượt chạy thử đầu tiên; luôn giữ sẵn nút E-Stop.
- [ ] **Kiểm tra Ollama:** Xác nhận `ollama list` có `qwen2.5vl:7b` và GPU VRAM đủ trống trước khi khởi chạy node.
