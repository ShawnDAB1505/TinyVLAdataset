[README_UBUNTU_MOVEIT.md](https://github.com/user-attachments/files/36082855/README_UBUNTU_MOVEIT.md)
# Tích hợp Pipeline Active NBV v2 + Conditional VLM + Tilted 6-DoF vào `Mr-QB/uet_ur3` (ROS 2 Humble & MoveIt 2)

Hướng dẫn này giả định máy **Ubuntu 22.04 (ROS 2 Humble)** của bạn đã cài đặt và build xong toàn bộ workspace `~/ur3_ws` từ repo điều khiển tay máy thực tế **[Mr-QB/uet_ur3](https://github.com/Mr-QB/uet_ur3)** (bao gồm sẵn `Universal_Robots_ROS2_Driver`, `susgrip_2f`, `ur3_moveit_control` và `ur_simulation_gz`).

Vì phần driver UR3e, ngón kẹp **SUSGrip 2F**, MoveIt 2, RViz và script hiệu chuẩn Eye-in-Hand đều đã có sẵn trong `uet_ur3`, bạn **không cần upload lại URDF/SUSGrip hay cài lại ROS 2** — chỉ cần thêm phần lõi nhận thức & suy luận (~30 MB) của chúng ta vào chung workspace `~/ur3_ws`.

---

## 1. Chỉ cần đẩy đúng 7 file này lên GitHub (hoặc chép sang `~/ur3_ws`)

Tổng dung lượng **~30 MB**, hoàn toàn không phụ thuộc `pybullet`:

```text
ur3_active_nbv/
├── README.md                          # File hướng dẫn này
├── assets/
│   └── lerobot_3_contexts_blueprint.png  # Bản vẽ & ảnh 3D tham chiếu kịch bản thực tế ngoài đời
├── core/
│   ├── unified_nbv_planner.py         # Base NBV Planner
│   ├── unified_nbv_planner_v2.py      # Adaptive Two-Tier CAL-NBV v2 (4 Coarse + 3 Refinement)
│   ├── voxel_grid_nbv.py              # Bản đồ Voxel 3D + Raycasting + Shannon Entropy
│   ├── unified_vlm_reasoner.py        # Qwen2.5-VL + KnowNo + ECoT + Freeze H=5
│   ├── benchmark_profiler.py          # Bộ đo độ trễ (được unified_vlm_reasoner import)
│   └── tilted_6dof_grasp_planner.py   # Quét 12 góc Yaw + Gắp nghiêng 6-DoF né Camera (-10.7 cm)
├── weights/
│   └── yoloe-26s-seg.pt               # Trọng số nhận diện YOLOE (~30 MB)
└── scripts/
    └── active_nbv_moveit_node.py      # Node cầu nối ROS 2 nối core/ vào MoveIt 2 & SUSGrip
```

---

## 2. Cài đặt bổ sung trên máy Ubuntu (sau khi đã xong `Mr-QB/uet_ur3`)

Chỉ cần cài thêm thư viện AI/Thị giác, `pymoveit2` và Ollama (`qwen2.5vl:7b`):

```bash
# 1. Đưa repo lõi của bạn vào chung workspace ~/ur3_ws/src của uet_ur3
cd ~/ur3_ws/src
git clone https://github.com/<USERNAME>/<REPO_NAME>.git ur3_active_nbv

# (Khuyến nghị) Thêm pymoveit2 để gọi MoveIt 2 trực tiếp từ Python
git clone https://github.com/AndrejOrsula/pymoveit2.git

# 2. Cài thư viện Python cho YOLOE, 3D Voxel và xử lý ảnh
pip3 install --upgrade pip
pip3 install ultralytics opencv-python numpy scipy open3d

# 3. Cài thêm gói RealSense (nếu máy chưa có)
sudo apt update && sudo apt install -y \
  ros-humble-realsense2-camera \
  ros-humble-cv-bridge

# 4. Cài Ollama và tải Qwen2.5-VL 7B cho luồng suy luận VLM có điều kiện
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5vl:7b

# 5. Build lại workspace ~/ur3_ws
cd ~/ur3_ws
colcon build --symlink-install
source ~/ur3_ws/install/setup.bash
```

---

## 3. Bước chuẩn bị 1 lần duy nhất: Hiệu chuẩn Camera Eye-in-Hand

Khi gắn camera RealSense lên cổ tay UR3e thật, chạy đúng bộ script hiệu chuẩn có sẵn của `Mr-QB/uet_ur3` để lấy ma trận biến đổi chính xác $T_{\text{cam}}^{\text{tool0}}$ (sai số `< 3 mm`):

```bash
# Terminal 1: Camera RealSense
source ~/ur3_ws/install/setup.bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true initial_reset:=true

# Terminal 2: Driver UR3e thật
source ~/ur3_ws/install/setup.bash
ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur3e robot_ip:=192.168.1.10 launch_rviz:=false

# Terminal 3: Phát hiện ArUco Marker
source ~/ur3_ws/install/setup.bash
ros2 launch ur3_moveit_control eye_in_hand_calib.launch.py

# Terminal 4: Chạy script thu mẫu & tính ma trận Hand-Eye
source ~/ur3_ws/install/setup.bash
python3 ~/ur3_ws/src/uet_ur3/ur3_moveit_control/scripts/realsense_calib_eye_in_hand.py
```
> Nhấn `Enter` để thu ít nhất 5 tư thế tay máy khác nhau → nhấn `c` + `Enter` để tính ma trận $T_{\text{cam}}^{\text{tool0}}$ → cập nhật ma trận này vào `static_transform_publisher` hoặc node cầu nối của bạn.

---

## 4. Quy trình chạy thực tế (Mô phỏng Gazebo/RViz → Tay máy UR3e thật)

### Chế độ A: Chạy Mô phỏng trên Gazebo + MoveIt 2 + RViz (kiểm thử trước khi ra robot thật)

Mở **3 Terminal**:

```bash
# Terminal 1: Khởi chạy mô phỏng vật lý Gazebo (từ uet_ur3)
source ~/ur3_ws/install/setup.bash
ros2 launch ur_simulation_gz ur_sim_control.launch.py ur_type:=ur3e
```

```bash
# Terminal 2: Khởi chạy MoveIt 2 Server + RViz 2 (từ uet_ur3)
source ~/ur3_ws/install/setup.bash
ros2 launch ur3_moveit_control ur3_demo.launch.py ur_type:=ur3e use_sim_time:=true
```

```bash
# Terminal 3: Khởi chạy pipeline Active NBV + Conditional VLM + Tilted 6-DoF
source ~/ur3_ws/install/setup.bash
python3 ~/ur3_ws/src/ur3_active_nbv/scripts/active_nbv_moveit_node.py --use-sim-time
```

---

### Chế độ B: Chạy trên Tay máy UR3e + SUSGrip 2F + RealSense thật

#### Kiểm tra bắt buộc trên Teach Pendant UR3e:
1. Chuyển robot sang chế độ **Remote Control**.
2. Mở chương trình chứa node **External Control** (đã trỏ đúng IP máy Ubuntu).
3. Nhấn nút **Play** trên Teach Pendant.

#### Mở 5 Terminal theo đúng thứ tự:

```bash
# Terminal 1: Driver phần cứng UR3e thật (đổi robot_ip nếu mạng LAN khác 192.168.1.10)
source ~/ur3_ws/install/setup.bash
ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur3e \
  robot_ip:=192.168.1.10 \
  launch_rviz:=false
```

```bash
# Terminal 2: MoveIt 2 Server + RViz 2 (tắt sim time)
source ~/ur3_ws/install/setup.bash
ros2 launch ur3_moveit_control ur3_demo.launch.py \
  ur_type:=ur3e \
  use_sim_time:=false
```

```bash
# Terminal 3: Giao tiếp phần cứng tay kẹp SUSGrip 2F qua cổng USB-RS485
sudo chmod 666 /dev/ttyUSB0
source ~/ur3_ws/install/setup.bash
ros2 run susgrip_2f_hardware hardware_interface \
  --ros-args -p serial_port:=/dev/ttyUSB0 \
  -r /susgrip/joint_states:=/joint_states
```

```bash
# Terminal 4: Camera Eye-in-Hand RealSense (căn chỉnh Depth khớp RGB)
source ~/ur3_ws/install/setup.bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true initial_reset:=true
```

```bash
# Terminal 5: Chạy node pipeline Active NBV + Conditional VLM + Tilted 6-DoF
source ~/ur3_ws/install/setup.bash
python3 ~/ur3_ws/src/ur3_active_nbv/scripts/active_nbv_moveit_node.py
```

---

## 5. Điểm nối giữa `core/` của chúng ta và các thành phần trong `Mr-QB/uet_ur3`

| Thành phần trong `core/` | Kết nối trực tiếp vào `uet_ur3` (ROS 2 Humble) |
|---|---|
| **Cảm biến RGB-D & TF (`Overview` + `NBV`)** | Subscribe `/camera/color/image_raw` & `/camera/aligned_depth_to_color/image_raw` từ `realsense2_camera`; đọc TF `base_link → camera_color_optical_frame` qua `tf2_ros` (từ kết quả hiệu chuẩn ở Mục 3). |
| **Di chuyển tay máy (4 Coarse + 3 Refinement + 6-DoF Tilted)** | Gửi tư thế khớp `OVERVIEW_JOINTS_DEG = [-31, -90, 31, -49, -90, -121]°` và quỹ đạo `PoseStamped` (Cartesian) tới **MoveIt 2 Server** đang chạy bởi `ur3_moveit_control/ur3_demo.launch.py`. |
| **Điều khiển kẹp SUSGrip & Tactile Recovery** | Gửi lệnh độ mở `u_open / u_close` tới controller của `susgrip_2f_hardware` và đọc trạng thái ngón kẹp trên `/joint_states` (đã remap từ `/susgrip/joint_states`). |
| **Conditional VLM (`unified_vlm_reasoner.py`)** | Gọi trực tiếp Ollama cục bộ tại `http://127.0.0.1:11434` (`qwen2.5vl:7b`), không phụ thuộc ROS 2. |

---

## 6. Checklist an toàn trước khi chạy trên UR3e thật
- [ ] Đã kiểm tra `ros2 topic echo /joint_states --once` thấy đủ cả 6 khớp UR3e và khớp ngón kẹp SUSGrip.
- [ ] Đã thêm hộp va chạm (`CollisionObject`) cho mặt bàn (`TABLE_Z`) và khối bọc camera cổ tay (`-10.7 cm` trên `tool0`) vào MoveIt Planning Scene.
- [ ] Giới hạn `max_velocity_scaling_factor = 0.15` và `max_acceleration_scaling_factor = 0.15` trong các lượt thử đầu tiên; luôn cầm sẵn nút **E-Stop**.
- [ ] Kiểm tra `curl http://127.0.0.1:11434/api/tags` xác nhận `qwen2.5vl:7b` sẵn sàng trước khi mở Terminal 5.

---

## 7. Kịch bản Thực nghiệm Ngoài đời thực (Real-World Tabletop Scenario)

Kịch bản cuối cùng để trình diễn trực tiếp trên tay máy **UR3e + SUSGrip 2F + RealSense** ngoài đời thực được thiết kế theo cấu hình **Real-World LeRobot Setup** (trích từ `scenario_real_lerobot_env.py`), chỉ cần **5 món đồ phổ thông** nhưng kiểm chứng trọn vẹn cả 3 trụ cột: **Che khuất trực diện → Active NBV v2 tìm khe mở → Gắp nghiêng 6-DoF không làm đổ vật cản**.

### Hình ảnh & Bản vẽ tham chiếu bố trí mặt bàn

![Real-World LeRobot Setup Blueprint](assets/lerobot_3_contexts_blueprint.png)

*(Khung trên bên phải là sơ đồ tọa độ mặt bàn thực tế; khung dưới bên trái là góc nhìn 3D PyBullet tương ứng; khung dưới bên phải là 3 góc tinh chỉnh `[VIEW A | VIEW B | VIEW C]` mà hệ thống sẽ tự động chụp.)*

### Danh sách đồ vật cần chuẩn bị & Tọa độ đặt trên mặt bàn

Hệ tọa độ gốc `(X = 0, Y = 0)` đặt tại **tâm đế `base_link` của UR3e** (`+X` hướng thẳng ra trước mặt robot, `+Y` sang trái robot, `-Y` sang phải robot):

| STT | Đồ vật cần chuẩn bị ngoài đời | Kích thước khuyến nghị | Tọa độ `(X, Y)` từ `base_link` | Vai trò trong kịch bản |
|---:|---|---|---|---|
| 1 | **Hộp bơ / Hộp phô mai / Hộp thuốc nhỏ** *(màu vàng/nổi bật — `butter`)* | Dài `9–10 cm`, rộng **`4–5 cm`** *(nhỏ hơn độ mở SUSGrip `8,5 cm`)*, cao `3–4 cm`, nặng `100–200 g` | **`(39 cm, 0 cm)`** | **Vật mục tiêu (Target)** cần gắp đặt lên đĩa. |
| 2 | **Hộp sữa tươi giấy** *(loại 500ml hoặc 1L — `milk`)* | Rộng `6–7 cm`, cao **`14–18 cm`** *(nên có nước/cát nhẹ bên trong để đứng vững)* | **`(31 cm, 0 cm)`** | **Tường chắn chính diện:** Che khuất hoàn toàn hộp bơ từ góc nhìn Overview. |
| 3 | **Lon nước ngọt / Lon đồ hộp** *(`can`)* | Đường kính `~6,5 cm`, cao `11–12 cm` | **`(39 cm, +9,5 cm)`** *(sườn trái)* | **Vật cản sườn trái:** Chắn hành lang tiếp cận bên trái (`1 Blocker`). |
| 4 | **Chai nước / Chai sốt** *(`bottle`)* | Đường kính `~6–7 cm`, cao `18–20 cm` | **`(44 cm, -14 cm)`** *(sườn phải lùi xa)* | **Vật cản sườn phải:** Đặt lùi xa để chừa khe hở `VIEW A` (`0 Blocker`) cho NBV v2 tìm ra. |
| 5 | **Đĩa sứ trắng / Khay đích** *(`plate`)* | Đường kính `18–20 cm`, thành thấp | **`(22 cm, -32 cm)`** *(góc phải gần robot)* | **Vị trí đích** thả hộp bơ sau khi gắp. |
| 6 | **Vùng đệm trống (`Staging Area`)** | Diện tích trống `20 × 20 cm` | **`(22 cm, +25..+35 cm)`** *(góc trái)* | Chỗ đặt tạm vật cản nếu VLM quyết định dời `milk` hoặc `can`. |

### Chuẩn bị mặt bàn thực tế trong 5 phút
1. **Dán băng dính giấy làm lưới tọa độ:** Dùng thước đo từ tâm đế UR3e ra `X = 31 cm`, `39 cm`, `44 cm` và sang hai bên `Y = +9,5 cm`, `-14 cm`, `-32 cm`; đánh dấu 5 vị trí bằng dấu `+` nhỏ để dễ lặp lại nhiều lượt thử nghiệm.
2. **Kiểm tra ma sát & ánh sáng:** Đảm bảo mặt bàn không bị chói đèn phản quang trực tiếp (tránh nhiễu Depth của RealSense D435) và hộp bơ có bề mặt cứng, không quá trơn để 2 má kẹp SUSGrip ôm chắc.
3. **Kỳ vọng khi chạy thành công:**
   - **Overview Scan:** Camera bị hộp sữa `milk` chắn phía trước, không thấy hoặc chỉ thấy mép hộp bơ.
   - **Active NBV v2:** Robot nâng tay lên trần an toàn `z_safe` (cao hơn đỉnh chai/hộp sữa), quét 4 góc thô + 3 góc tinh chỉnh → phát hiện hành lang mở **`VIEW A`** phía sườn phải (`0 Blocker`).
   - **Thực thi 6-DoF Tilted:** Tay máy hạ nghiêng qua khe hở sườn phải (giữ cụm camera `-10,7 cm` tránh xa hộp sữa & lon), gắp gọn hộp bơ đặt lên đĩa trắng mà **không làm xê dịch (> 1,5 cm) hộp sữa, lon hay chai nước**.

