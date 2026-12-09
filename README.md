[Uploading README_UBUNTU_MOVEIT.md…]()
# Tích hợp Pipeline Active NBV v2 + Conditional VLM + Tilted 6-DoF vào `Mr-QB/uet_ur3` (Mô hình Lai 2 Máy qua LAN: Ubuntu `/media/d3/shawn_ws` + Windows VLM Server)

Hướng dẫn này triển khai theo **mô hình lai 2 máy qua mạng LAN (Cách 3)** để tối ưu sự gọn nhẹ và không phải cài lại VLM:
- **Máy Ubuntu 22.04 (`/media/d3/shawn_ws`):** Chạy `Mr-QB/uet_ur3` (ROS 2 Humble, MoveIt 2, RViz, UR3e Driver, SUSGrip 2F, RealSense) + lõi nhận thức YOLOE/NBV v2/Tilted 6-DoF (~31 MB, lưu 100% trên ổ phụ `/media/d3/shawn_ws`, **không cần cài Ollama hay tải 6 GB model**).
- **Máy Windows (máy hiện tại của bạn):** Làm **VLM Server** phục vụ sẵn `qwen2.5vl:7b` qua mạng LAN tại cổng `11434`.

```text
[Máy Ubuntu Lab: /media/d3/shawn_ws]                      [Máy Windows: VLM Server]
 UR3e + SUSGrip + RealSense + MoveIt 2  ── HTTP LAN ──▶  Ollama (qwen2.5vl:7b trên GPU)
 YOLOE + Active NBV v2 + Tilted 6-DoF   ◀── JSON/Logprobs ──  http://<IP_WINDOWS>:11434
```

---

## 1. Danh sách file cần đẩy lên GitHub (Repo lõi ~31 MB)

Toàn bộ driver UR3e, ngón kẹp **SUSGrip 2F**, MoveIt 2, RViz và script hiệu chuẩn Eye-in-Hand đã có sẵn trong `Mr-QB/uet_ur3`. Bạn chỉ cần đẩy repo lõi của chúng ta gồm các file sạch `pybullet`:

```text
ur3_active_nbv/
├── README.md                                  # File hướng dẫn này
├── assets/
│   ├── lerobot_3_contexts_blueprint.png       # Bản vẽ & ảnh 3D kịch bản thực tế cơ bản
│   └── lerobot_hard_realworld_blueprint.png   # Bản vẽ 2 kịch bản nâng cao (S4-Hard & S5-Hard)
├── core/
│   ├── unified_nbv_planner.py                 # Base NBV Planner
│   ├── unified_nbv_planner_v2.py              # Adaptive Two-Tier CAL-NBV v2 (4 Coarse + 3 Refinement)
│   ├── voxel_grid_nbv.py                      # Bản đồ Voxel 3D + Raycasting + Shannon Entropy
│   ├── unified_vlm_reasoner.py                # Qwen2.5-VL + KnowNo + ECoT + Freeze H=5
│   ├── benchmark_profiler.py                  # Bộ đo độ trễ (được unified_vlm_reasoner import)
│   └── tilted_6dof_grasp_planner.py           # Quét 12 góc Yaw + Gắp nghiêng 6-DoF né Camera (-10.7 cm)
├── weights/
│   └── yoloe-26s-seg.pt                       # Trọng số nhận diện YOLOE (~30 MB)
└── scripts/
    └── active_nbv_moveit_node.py              # Node cầu nối ROS 2 nối core/ vào MoveIt 2 & SUSGrip
```

---

## 2. Cài đặt Workspace & Thư viện Python hoàn toàn trên `/media/d3/shawn_ws`

Giả định bạn đã cài sẵn ROS 2 Humble và đã clone/build `Mr-QB/uet_ur3` trong `/media/d3/shawn_ws/src/uet_ur3`. *(Nếu chưa, chỉ cần `cd /media/d3/shawn_ws/src && git clone https://github.com/Mr-QB/uet_ur3.git` trước khi chạy các bước dưới đây.)*

### Bước 2.1: Tạo thư mục & chuyển toàn bộ cache sang ổ `/media/d3/shawn_ws`
```bash
mkdir -p /media/d3/shawn_ws/src \
         /media/d3/shawn_ws/.cache/pip \
         /media/d3/shawn_ws/.cache/torch \
         /media/d3/shawn_ws/.cache/huggingface

# Khai báo biến môi trường: toàn bộ cache lưu ở ổ D, VLM trỏ sang máy Windows qua LAN
# (Thay 192.168.1.50 bằng IP thật của máy Windows chạy Ollama ở Mục 3)
cat << 'EOF' >> ~/.bashrc

# === SHAWN_WS ON DRIVE D (/media/d3/shawn_ws) ===
export SHAWN_WS=/media/d3/shawn_ws
export PIP_CACHE_DIR=$SHAWN_WS/.cache/pip
export TORCH_HOME=$SHAWN_WS/.cache/torch
export HF_HOME=$SHAWN_WS/.cache/huggingface
export OLLAMA_HOST=http://192.168.1.50:11434
export VLM_MODEL=qwen2.5vl:7b
EOF

source ~/.bashrc
```

### Bước 2.2: Clone repo lõi + `pymoveit2` vào `/media/d3/shawn_ws/src`
```bash
cd /media/d3/shawn_ws/src
git clone https://github.com/<USERNAME>/<REPO_NAME>.git ur3_active_nbv
git clone https://github.com/AndrejOrsula/pymoveit2.git
```

### Bước 2.3: Cài gói ROS 2 RealSense & tạo Python Virtual Env trên ổ D
```bash
# Cài gói RealSense + cv_bridge (nếu chưa có)
sudo apt update && sudo apt install -y \
  ros-humble-realsense2-camera \
  ros-humble-cv-bridge \
  python3-venv

# Tạo môi trường Python ngay trên ổ D (dùng --system-site-packages để import được rclpy của ROS 2)
python3 -m venv --system-site-packages /media/d3/shawn_ws/.venv
source /media/d3/shawn_ws/.venv/bin/activate

# Cài thư viện AI / Thị giác (tất cả lưu trong /media/d3/shawn_ws/.venv, không tốn ổ chính!)
pip install --upgrade pip
pip install ultralytics opencv-python numpy scipy open3d
```

### Bước 2.4: Build workspace `/media/d3/shawn_ws`
```bash
source /opt/ros/humble/setup.bash
cd /media/d3/shawn_ws
colcon build --symlink-install
source /media/d3/shawn_ws/install/setup.bash
```

---

## 3. Cấu hình Lõi VLM (`Qwen2.5-VL 7B`) theo Mô hình Lai 2 Máy qua LAN

Bạn **không cần cài Ollama hay tải lại 6 GB model bên Ubuntu** — chỉ cần mở Ollama sẵn có trên máy **Windows** lắng nghe mạng LAN và cho máy **Ubuntu** gọi sang:

### Bước 3.1: Trên máy Windows (mở Ollama nhận kết nối LAN — làm 1 lần)
Mở **PowerShell (Run as Administrator)** trên Windows và chạy:

```powershell
# 1. Cho phép Ollama lắng nghe mọi địa chỉ trong mạng LAN & giữ model 15 phút trên VRAM
[System.Environment]::SetEnvironmentVariable("OLLAMA_HOST", "0.0.0.0:11434", "User")
[System.Environment]::SetEnvironmentVariable("OLLAMA_KEEP_ALIVE", "15m", "User")

# 2. Mở cổng Firewall TCP 11434 để máy Ubuntu kết nối vào
New-NetFirewallRule -DisplayName "Ollama LAN 11434" -Direction Inbound -Protocol TCP -LocalPort 11434 -Action Allow

# 3. Xem địa chỉ IP LAN của máy Windows (ví dụ 192.168.1.50)
ipconfig | Select-String "IPv4"
```
> Sau đó **thoát hẳn biểu tượng Ollama ở khay hệ thống (Quit Ollama)** rồi mở lại Ollama (hoặc chạy `ollama serve` trong PowerShell mới) để áp dụng `0.0.0.0:11434`.

### Bước 3.2: Trên máy Ubuntu (trỏ sang Windows & kiểm tra kết nối)
Đảm bảo máy Ubuntu và máy Windows đang cùng mạng LAN (cùng router/switch). Thay `192.168.1.50` bằng IPv4 thật của máy Windows vừa xem ở Bước 3.1:

```bash
# 1. Kiểm tra Ubuntu nhìn thấy qwen2.5vl:7b trên máy Windows
export OLLAMA_HOST=http://192.168.1.50:11434
curl $OLLAMA_HOST/api/tags
# -> Phải trả về JSON có "qwen2.5vl:7b"

# 2. Kiểm tra trực tiếp module UnifiedVLMReasoner kết nối thành công qua LAN
source /media/d3/shawn_ws/.venv/bin/activate
python3 -c "import sys; sys.path.append('/media/d3/shawn_ws/src/ur3_active_nbv/core'); from unified_vlm_reasoner import UnifiedVLMReasoner, OLLAMA_API_ROOT; r = UnifiedVLMReasoner(); print('Target VLM:', OLLAMA_API_ROOT, '| Ready:', r._ollama_available)"
# -> Phải in: Target VLM: http://192.168.1.50:11434 | Ready: True
```

*(Lưu ý: File `unified_vlm_reasoner.py` đã được cập nhật đọc trực tiếp biến môi trường `OLLAMA_HOST` thay vì cố định `127.0.0.1`, nên chỉ cần đặt `OLLAMA_HOST` là tự động gọi qua mạng LAN.)*

---

## 4. Hiệu chuẩn Camera Eye-in-Hand (Chạy 1 lần duy nhất khi lắp RealSense lên UR3e)

Sử dụng bộ script hiệu chuẩn có sẵn của `Mr-QB/uet_ur3` trong `/media/d3/shawn_ws`:

```bash
# Terminal 1: Camera RealSense
source /media/d3/shawn_ws/install/setup.bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true initial_reset:=true

# Terminal 2: Driver UR3e thật
source /media/d3/shawn_ws/install/setup.bash
ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur3e robot_ip:=192.168.1.10 launch_rviz:=false

# Terminal 3: Phát hiện ArUco Marker
source /media/d3/shawn_ws/install/setup.bash
ros2 launch ur3_moveit_control eye_in_hand_calib.launch.py

# Terminal 4: Chạy script thu mẫu & tính ma trận Hand-Eye T_tool0_camera
source /media/d3/shawn_ws/install/setup.bash
python3 /media/d3/shawn_ws/src/uet_ur3/ur3_moveit_control/scripts/realsense_calib_eye_in_hand.py
```
> Nhấn `Enter` để thu ít nhất 5 tư thế khác nhau → nhấn `c` + `Enter` để tính ma trận $T_{\text{cam}}^{\text{tool0}}$ (sai số mục tiêu `< 3 mm`).

---

## 5. Quy trình chạy thực tế (Gazebo/RViz → Tay máy UR3e thật)

### Chế độ A: Mô phỏng Gazebo + MoveIt 2 + RViz (Test an toàn trước khi ra tay máy thật)
```bash
# Terminal 1: Mô phỏng Gazebo (từ uet_ur3)
source /media/d3/shawn_ws/install/setup.bash
ros2 launch ur_simulation_gz ur_sim_control.launch.py ur_type:=ur3e

# Terminal 2: MoveIt 2 Server + RViz 2
source /media/d3/shawn_ws/install/setup.bash
ros2 launch ur3_moveit_control ur3_demo.launch.py ur_type:=ur3e use_sim_time:=true

# Terminal 3: Chạy Pipeline Active NBV + Conditional VLM + Tilted 6-DoF
source /media/d3/shawn_ws/install/setup.bash
source /media/d3/shawn_ws/.venv/bin/activate
python3 /media/d3/shawn_ws/src/ur3_active_nbv/scripts/active_nbv_moveit_node.py --use-sim-time
```

### Chế độ B: Chạy trên Tay máy UR3e + SUSGrip 2F + RealSense thật
**Trên Teach Pendant UR3e:** Chuyển sang **Remote Control** → mở chương trình **External Control** (trỏ đúng IP máy Ubuntu) → bấm **Play**.

```bash
# Terminal 1: Driver UR3e thật (đổi robot_ip nếu mạng LAN khác 192.168.1.10)
source /media/d3/shawn_ws/install/setup.bash
ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur3e robot_ip:=192.168.1.10 launch_rviz:=false

# Terminal 2: MoveIt 2 Server + RViz 2 (tắt sim time)
source /media/d3/shawn_ws/install/setup.bash
ros2 launch ur3_moveit_control ur3_demo.launch.py ur_type:=ur3e use_sim_time:=false

# Terminal 3: Giao tiếp phần cứng tay kẹp SUSGrip 2F qua cổng USB-RS485
sudo chmod 666 /dev/ttyUSB0
source /media/d3/shawn_ws/install/setup.bash
ros2 run susgrip_2f_hardware hardware_interface \
  --ros-args -p serial_port:=/dev/ttyUSB0 \
  -r /susgrip/joint_states:=/joint_states

# Terminal 4: Camera Eye-in-Hand RealSense
source /media/d3/shawn_ws/install/setup.bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true initial_reset:=true

# Terminal 5: Chạy Pipeline Active NBV + Conditional VLM + Tilted 6-DoF
source /media/d3/shawn_ws/install/setup.bash
source /media/d3/shawn_ws/.venv/bin/activate
python3 /media/d3/shawn_ws/src/ur3_active_nbv/scripts/active_nbv_moveit_node.py
```

---

## 6. Checklist An toàn & Giới hạn Lực kẹp SUSGrip 2F thật

- [ ] `ros2 topic echo /joint_states --once` thấy đủ 6 khớp UR3e + khớp ngón kẹp SUSGrip.
- [ ] Đã khai báo hộp va chạm (`CollisionObject`) cho mặt bàn (`TABLE_Z`) và khung camera cổ tay (`-10,7 cm` trên `tool0`) trong MoveIt Planning Scene.
- [ ] Giới hạn `max_velocity_scaling_factor = 0.15` và `max_acceleration_scaling_factor = 0.15` trong các lượt chạy thử đầu tiên; luôn cầm sẵn nút **E-Stop**.
- [ ] `curl $OLLAMA_HOST/api/tags` trên máy Ubuntu xác nhận kết nối thành công tới `qwen2.5vl:7b` đang chạy trên máy Windows qua LAN.

### 6.1. Bảng Độ mở & Giới hạn Lực/Dòng kẹp an toàn *(chống nát vật & chống cháy servo)*

> **CẢNH BÁO:** Khi chạy trên **SUSGrip 2F thật**, **TUYỆT ĐỐI KHÔNG** gửi lệnh đóng kịch `grip_close = 0.0` như trong PyBullet. Bắt buộc áp dụng 2 lớp bảo vệ:
> 1. **Đóng theo bề rộng vật (`w_close = w_obj − Δ_squeeze`):** chỉ ép thêm `2–5 mm` từ `u_contact`.
> 2. **Giới hạn dòng (`Current Limit`) + `Stall-Hold`:** khi dòng servo đạt ngưỡng hoặc vị trí `/joint_states` đứng yên `> 150 ms`, chuyển ngay sang giữ vị trí (**Hold**).

| Nhóm vật thể thực tế | Bề rộng `w_obj` | Độ mở trước khi hạ (`w_open`) | Độ đóng mục tiêu (`w_close`) | Lực kẹp khuyến nghị (`F_grip`) | Giới hạn dòng servo (`% I_max`) |
|---|---|---|---|---|---|
| **Hộp bơ / Hộp thuốc (`butter`)** | `4,0 – 5,0 cm` | `w_obj + 2,0 cm` (`~6,5 cm`) | `w_obj − 0,4 cm` (`~4,1 cm`) | **`5 – 8 N`** | **`15% – 20%`** |
| **Hộp sữa giấy (`milk`)** | `6,0 – 7,0 cm` | `w_obj + 1,5 cm` (`~8,2 cm`) | `w_obj − 0,5 cm` (`~6,0 cm`) | **`6 – 10 N`** | **`20% – 25%`** |
| **Lon nước / Chai nhựa (`can`, `bottle`)** | `6,0 – 6,8 cm` | `w_obj + 1,5 cm` (`~8,2 cm`) | `w_obj − 0,3 cm` (`~6,0 cm`) | **`10 – 16 N`** | **`25% – 35%`** |
| **Thành bát úp (`bowl` — Rim Grasp)** | `0,5 – 1,0 cm` | `3,5 – 4,5 cm` | `w_obj − 0,15 cm` | **`12 – 18 N`** | **`30% – 40%`** |
| **Kéo / Vật cứng nhỏ (`scissors`)** | `1,0 – 2,0 cm` | `4,5 – 5,5 cm` | `w_obj − 0,2 cm` | **`12 – 18 N`** | **`30% – 40%`** |

---

## 7. Các Kịch bản Thực nghiệm Ngoài đời thực (Từ Cơ bản → Nâng cao)

Hệ tọa độ gốc `(X = 0, Y = 0)` đặt tại **tâm đế `base_link` của UR3e** (`+X` hướng ra trước mặt robot, `+Y` sang trái robot, `-Y` sang phải robot).

### 7.1. Kịch bản Cơ bản — Real-World LeRobot Setup (5 món đồ, 0 dời vật)

![Real-World LeRobot Setup Blueprint](assets/lerobot_3_contexts_blueprint.png)

| STT | Đồ vật cần chuẩn bị | Kích thước khuyến nghị | Tọa độ `(X, Y)` từ `base_link` | Vai trò |
|---:|---|---|---|---|
| 1 | **Hộp bơ / Hộp thuốc (`butter`)** | Rộng **`4–5 cm`**, dài `9–10 cm`, cao `3–4 cm` | **`(39 cm, 0 cm)`** | **Target** cần gắp lên đĩa. |
| 2 | **Hộp sữa giấy 500ml–1L (`milk`)** | Rộng `6–7 cm`, cao `14–18 cm` | **`(31 cm, 0 cm)`** | Tường chắn trực diện Overview. |
| 3 | **Lon nước ngọt / đồ hộp (`can`)** | Đường kính `~6,5 cm`, cao `11–12 cm` | **`(39 cm, +9,5 cm)`** | Chắn sườn trái (`1 Blocker`). |
| 4 | **Chai nước / Chai sốt (`bottle`)** | Đường kính `~6–7 cm`, cao `18–20 cm` | **`(44 cm, -14 cm)`** | Đặt lùi xa để mở khe `VIEW A` (`0 Blocker`). |
| 5 | **Đĩa sứ trắng (`plate`)** | Đường kính `18–20 cm` | **`(22 cm, -32 cm)`** | Đích thả vật (`Staging`: `(22, +28)`). |

### 7.2. Hai Kịch bản Nâng cao Độ khó (`Scenario 4-Hard` & `Scenario 5-Hard`)

![Hard Real-World Benchmarks Blueprint](assets/lerobot_hard_realworld_blueprint.png)

#### A. Scenario 4-Hard: Hẻm hẹp khóa kín 4 mặt + Bẫy Camera *(Khó hơn S4 LIBERO-Spatial)*
- **Bố trí:** `Butter` tại `(39, 0)` bị vây kín cả 4 phía: `Milk` 18 cm tại `(31, -2)`, `Bottle` 20 cm tại `(39, -8,5)` *(bẫy va chạm camera `-10,7 cm`)*, `Can` 12 cm tại `(39, +8,0)` *(vật tối ưu cần dời)*, `Box` `(47, +4)` & `Cup` `(46, -6)` khóa mặt sau. Đĩa `(22, -32)`, Staging `(22, +28)`.
- **Hành vi kỳ vọng:** NBV v2 phát hiện 4 mặt đều bị khóa → **Conditional VLM** chọn dời đúng `Can` sang Staging (tránh đụng `Bottle` 20 cm) → **Tilted 6-DoF** nghiêng qua khe trái gắp `Butter` lên đĩa mà không đổ 4 vật còn lại.

#### B. Scenario 5-Hard: Tháp úp kín 2 tầng + Vật gây nhiễu *(Khó hơn S5 LIBERO-Goal)*
- **Bố trí:** Tại `(39, 0)` xếp tháp 3 lớp: dưới cùng là `Butter`, úp kín 100% bằng **bát úp ngược (`bowl_cover`, Ø 14–16 cm)**, đặt **lon `Can`** đè ngay lên đáy bát. `Milk` 18 cm tại `(32, -11)` *(bẫy camera)*; **vật gây nhiễu màu vàng (`distractor`)** đặt lộ thiên tại `(35, +13)`. Đĩa `(22, -32)`; 2 ô Staging: `Stage 1 = (22, +24)` (`Can`), `Stage 2 = (34, +28)` (`Bowl`).
- **Hành vi kỳ vọng:** NBV v2 không thấy `Butter` → **Conditional VLM + KnowNo** loại trừ `distractor`, tháo gỡ đúng thứ tự **(1) `Can` → Stage 1**, **(2) `Bowl` → Stage 2** → **Re-scan Overview** thấy `Butter` → **Tilted 6-DoF** né `Milk` gắp đặt lên đĩa đích.
