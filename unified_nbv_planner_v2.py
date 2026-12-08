"""
unified_nbv_planner_v2.py
=============================================================================
BỘ HOẠCH ĐỊNH GÓC NHÌN CHỦ ĐỘNG THẾ HỆ 2 (COARSE-TO-FINE ACTIVE NBV PLANNER V2)
File thử nghiệm độc lập — Giữ nguyên hoàn toàn unified_nbv_planner.py (V1).

Kiến trúc 2 Giai đoạn (Coarse-to-Fine Active NBV) + 1 Lần Gọi VLM Tổng Hợp:
-----------------------------------------------------------------------------
1. GIAI ĐOẠN 1 — THĂM DÒ THÔ (4 COARSE NBV VIEWS):
   - Kế thừa toàn bộ bộ chấm điểm gốc của UnifiedNBVPlanner (Scan-RL InfoGain,
     ACE-NBV Affordance, VISO-Grasp Co-Visibility, Angular Novelty, Collision-Free IK).
   - Robot di chuyển qua 4 góc nhìn NBV để thu thập đám mây điểm 3D (RGB-D) và
     nhận diện vật thể (YOLOE + Depth Projection).

2. BỘ TÍNH TOÁN BÙ TRỪ & SINH 3 VIEW MỚI (COMPENSATION & 3 REFINEMENT VIEWS):
   - Từ thông tin tích lũy của Overview + 4 NBV đầu, dựng bản đồ Voxel 3D cục bộ
     quanh mục tiêu (Occupied / Free / Unknown Shadow).
   - Áp dụng phép chấm điểm bù trừ (Compensation Scoring):
     * Trừ điểm nặng các hướng đã bị chứng minh là chắn dày đặc ở 4 NBV đầu.
     * Nấc 2 (Minimal Obstacle Removal Corridor): Quét hành lang thể tích má kẹp 3D
       (Swept Gripper Volume) để đếm số vật cản tối thiểu C(theta) và khe hở (Clearance).
     * Nấc 3 (Voxel Uncertainty / Entropy): Đo độ bất định thể tích H(theta) tại các
       hành lang tiềm năng để soi kỹ những góc có ít vật cản nhất.
   - Sinh cố định 3 View mới: [VIEW A], [VIEW B], [VIEW C] (KHÔNG dừng sớm / No Early Exit).

3. GIAI ĐOẠN 2 — QUÉT ĐẦY ĐỦ 3 VIEW MỚI & PHÂN TÍCH VLM (SINGLE MULTI-VIEW CALL):
   - Robot lần lượt bay tới cả 3 view mới ([VIEW A], [VIEW B], [VIEW C]), chụp lại RGB-D
     và quét lại đầy đủ (cập nhật Voxel Entropy, Clearance, và danh sách vật cản).
   - Ghép 3 ảnh [VIEW A | VIEW B | VIEW C] kèm thông số hình học 3D thành 1 ảnh Multi-View
     duy nhất và gọi VLM đúng 1 lần (hỗ trợ cả Local VLM lẫn Cloud API Key) để:
     (a) Chọn View tốt nhất trong 3 view mới để tiến hành gắp.
     (b) Quyết định gắp trực tiếp (0 remove) hoặc chỉ dọn tối thiểu vật cản trên view đó.
=============================================================================
"""

import os
import json
import time
import base64
import urllib.request
import math
import cv2
import numpy as np
import pybullet as p

from unified_nbv_planner import UnifiedNBVPlanner


class UnifiedNBVPlannerV2(UnifiedNBVPlanner):
    """
    Bộ hoạch định Active NBV V2 (4 Coarse NBVs -> [VLM Occlusion Fail-Safe nếu chưa thấy] ->
    3 Fine Refinement Views -> Adaptive Narrow-Gap Gripper Threading + 1 Multi-View VLM Decision).
    Kế thừa 100% các hàm nền tảng từ UnifiedNBVPlanner (V1) để đảm bảo tương thích ngược tuyệt đối.
    """

    # Bề rộng kẹp danh định (m) của từng loại vật thể thực nghiệm (Newstart, YCB, LIBERO)
    OBJECT_GRASP_WIDTH_M = {
        "scissors":        0.018,
        "red_cube":        0.030,
        "cube":            0.030,
        "butter":          0.0366,
        "cream_cheese":    0.0366,
        "iphone":          0.035,
        "banana":          0.034,
        "car_toy":         0.038,
        "book":            0.045,
        "purple_obstacle": 0.050,
        "obstacle":        0.050,
        "bottle":          0.058,
        "cup":             0.060,
        "can":             0.062,
        "apple":           0.056,
        "milk":            0.068,
        "box":             0.070,
        "cracked_box":     0.070,
        "bowl":            0.074,
        "cardboard":       0.078,
        "teapot":          0.068,
    }

    GRIP_TRANSIT_COMPACT = 0.006  # Khép gọn tay khi di chuyển NBV / bay trần cao (bề rộng phủ bì chỉ ~7.25cm)
    GRIP_GAP_THREAD_ENTRY = 0.006 # Khép gọn ngón tay khi luồn thẳng đứng qua khe hẹp giữa các vật cao

    @staticmethod
    def susgrip_inner_gap_from_open_val(open_val):
        """Hàm vật lý hiệu chuẩn từ URDF ur3e_susgrip: open_val -> khe hở lòng trong 2 ngón link 15 & 21 (m)."""
        return max(0.0, 1.015 * float(open_val) - 0.0081)

    @staticmethod
    def susgrip_outer_span_from_open_val(open_val):
        """Bề rộng phủ bì ngoài cùng của 2 ngón kẹp SUSGrip theo open_val (m): khép gọn 0.006 -> 7.25cm, mở 0.11 -> 17.6cm."""
        inner = max(0.0, 1.015 * float(open_val) - 0.0081)
        return float(inner + 0.0728)

    @staticmethod
    def susgrip_open_val_for_inner_gap(desired_inner_m, min_val=0.016, max_val=0.092):
        """Tính giá trị điều khiển open_val vừa đủ để tạo khe hở lòng trong `desired_inner_m` (không mở banh tối đa)."""
        raw_u = (float(desired_inner_m) + 0.0081) / 1.015
        return float(np.clip(raw_u, min_val, max_val))

    @classmethod
    def infer_object_grasp_width(cls, target_name="object"):
        t_low = str(target_name or "object").lower()
        for k, w_val in cls.OBJECT_GRASP_WIDTH_M.items():
            if k in t_low:
                return float(w_val)
        return 0.036

    def compute_narrow_gap_gripper_profile(
        self,
        target_pos,
        azimuth_rad=0.0,
        target_name="object",
        voxel_map=None,
        fused_3d_objects=None,
        relocated_names=None,
        default_table_z=0.626,
    ):
        """
        CƠ CHẾ KHÉP TAY LUỒN KHE HẸP NHƯ TAY NGƯỜI (ADAPTIVE NARROW-GAP GRIPPER RETRACTION):
        - Thay vì luôn mở to hết cỡ (0.080 - 0.110 -> phủ bì 14.6 - 17.6cm gây va quệt),
          tay máy tự đo bề rộng khe hẹp xung quanh mục tiêu ở 2 tầng độ cao:
            (1) Tầng cổ hẹp phía trên (`upper_gap_m`, Z > Z_top + 1.5cm): nơi có thành vật cản cao hai bên.
            (2) Tầng eo kẹp sát vật (`waist_gap_m`, Z <= Z_top + 1.5cm): nơi 2 ngón kẹp ôm lấy thân vật.
        - Chiến lược 2 nấc như bàn tay con người:
            * Khi có vật cản lân cận (< 13.5cm -> `is_narrow_gap = True`):
              Khép gọn bàn tay (`grip_descent_entry = 0.006`, phủ bì chỉ 7.25cm) để luồn thẳng qua khe hẹp
              từ trên cao xuống sát đỉnh vật (`z_pre_open_delta = +2.6cm` trên `Z_descend`), tới sát vật mới
              mở vừa khít (`grip_snug = W_obj + 2 * 4.5mm`, vẫn lọt gọn trong khe hẹp) để kẹp!
            * Khi không gian thoáng: mở vừa vặn lịch sự (`W_obj + 2 * 7.5mm`), tuyệt đối không mở hết cỡ vô ích.
        """
        if fused_3d_objects is None:
            fused_3d_objects = {}
        if relocated_names is None:
            relocated_names = set()

        tx, ty = float(target_pos[0]), float(target_pos[1])
        tz = float(target_pos[2]) if len(target_pos) >= 3 else float(default_table_z + 0.018)
        w_obj = self.infer_object_grasp_width(target_name)
        z_target_top = max(tz + 0.018, default_table_z + 0.032)

        # Trục đóng/mở của 2 má kẹp vuông góc với hướng tiếp cận azimuth_rad
        dir_x = math.cos(azimuth_rad)
        dir_y = math.sin(azimuth_rad)
        jaw_axis = np.array([-dir_y, dir_x], dtype=np.float64)
        approach_axis = np.array([dir_x, dir_y], dtype=np.float64)

        left_upper_min, right_upper_min = 0.16, 0.16
        left_waist_min, right_waist_min = 0.16, 0.16
        nearby_obstacle_detected = False

        for obj_name, obj_info in fused_3d_objects.items():
            if obj_name in relocated_names or obj_info is None:
                continue
            opos = obj_info.get("pos", None)
            if opos is None:
                continue
            ox, oy = float(opos[0]), float(opos[1])
            oz = float(opos[2]) if len(opos) >= 3 else float(default_table_z + 0.05)
            d_xy = math.hypot(ox - tx, oy - ty)
            if d_xy < 0.015:
                continue
            if d_xy < 0.135:
                nearby_obstacle_detected = True

            rel_xy = np.array([ox - tx, oy - ty], dtype=np.float64)
            along = abs(float(np.dot(rel_xy, approach_axis)))
            if along > 0.075:
                continue

            signed_lat = float(np.dot(rel_xy, jaw_axis))
            rad = 0.044 if ("box" in obj_name or "milk" in obj_name or "bowl" in obj_name or "cardboard" in obj_name) else 0.034
            free_half = max(0.018, abs(signed_lat) - rad)

            if signed_lat >= 0.0:
                right_waist_min = min(right_waist_min, free_half)
                if oz > z_target_top:
                    right_upper_min = min(right_upper_min, free_half)
            else:
                left_waist_min = min(left_waist_min, free_half)
                if oz > z_target_top:
                    left_upper_min = min(left_upper_min, free_half)

        if voxel_map is not None:
            pts = voxel_map.get("merged_points", np.zeros((0, 3), dtype=np.float32))
            if len(pts) > 0:
                rel_xy_pts = pts[:, :2] - np.array([[tx, ty]], dtype=np.float32)
                along_pts = np.abs(rel_xy_pts[:, 0] * dir_x + rel_xy_pts[:, 1] * dir_y)
                lat_signed = -rel_xy_pts[:, 0] * dir_y + rel_xy_pts[:, 1] * dir_x
                # Loại trừ chính các điểm của vật mục tiêu ở tâm (|lat| > w_obj*0.58)
                band_mask = (along_pts <= 0.042) & (np.abs(lat_signed) > max(0.022, w_obj * 0.62)) & (np.abs(lat_signed) < 0.15)
                upper_pts = band_mask & (pts[:, 2] > z_target_top + 0.012)
                if np.any(upper_pts):
                    nearby_obstacle_detected = True
                    pos_lat = lat_signed[upper_pts & (lat_signed > 0)]
                    neg_lat = -lat_signed[upper_pts & (lat_signed < 0)]
                    if len(pos_lat) >= 4:
                        right_upper_min = min(right_upper_min, float(np.percentile(pos_lat, 10)))
                    if len(neg_lat) >= 4:
                        left_upper_min = min(left_upper_min, float(np.percentile(neg_lat, 10)))

        upper_gap_m = float(2.0 * min(left_upper_min, right_upper_min))
        waist_gap_m = float(2.0 * min(left_waist_min, right_waist_min))
        is_narrow_gap = bool(nearby_obstacle_detected or upper_gap_m < 0.145 or waist_gap_m < 0.135)

        # Độ mở vừa khít quanh vật: khe hở mỗi bên 4.5mm khi hẹp, 6.0mm khi thoáng (không bao giờ banh rộng hết cỡ)
        side_margin = 0.0045 if is_narrow_gap else 0.0060
        desired_inner = w_obj + 2.0 * side_margin
        # Nếu khe eo hẹp hơn, ép sát margin xuống tối thiểu 3.5mm/bên miễn vẫn rộng hơn vật gắp!
        max_allowed_inner = max(w_obj + 0.007, waist_gap_m - 0.0728 - 0.004)
        adapted_inner = min(desired_inner, max_allowed_inner) if is_narrow_gap else desired_inner
        adapted_inner = max(w_obj + 0.007, adapted_inner)

        grip_snug = self.susgrip_open_val_for_inner_gap(adapted_inner, min_val=0.024, max_val=0.088)
        outer_snug = self.susgrip_outer_span_from_open_val(grip_snug)
        outer_folded = self.susgrip_outer_span_from_open_val(self.GRIP_GAP_THREAD_ENTRY)

        # Chiến lược bàn tay người: LUÔN khép gọn (0.006 -> phủ bì 7.25cm) khi bay ngang & hạ xuống qua không gian hẹp,
        # đi đến sát vật cần gắp mới mở vừa khít (grip_snug)!
        open_at_target_only = True
        grip_descent_entry = float(self.GRIP_GAP_THREAD_ENTRY)
        narrow_gap_threadable = bool((upper_gap_m >= outer_folded - 0.004) and (waist_gap_m >= outer_snug - 0.006))

        return {
            "target_name": str(target_name),
            "target_width_m": round(w_obj, 4),
            "grip_transit": float(self.GRIP_TRANSIT_COMPACT),
            "grip_descent_entry": round(grip_descent_entry, 4),
            "grip_snug": round(grip_snug, 4),
            "open_at_target_only": open_at_target_only,
            "z_pre_open_delta": 0.026,
            "is_narrow_gap": is_narrow_gap,
            "narrow_gap_threadable": narrow_gap_threadable,
            "upper_gap_m": round(upper_gap_m, 4),
            "waist_gap_m": round(waist_gap_m, 4),
            "outer_span_folded_m": round(outer_folded, 4),
            "outer_span_snug_m": round(outer_snug, 4),
            "effective_half_width_m": round(0.5 * (outer_folded if open_at_target_only else outer_snug), 4),
        }

    def __init__(
        self,
        w_info=3.5,
        w_aff=2.5,
        w_covis=2.2,
        w_nov=4.0,
        w_reach=1.5,
        w_mot=0.2,
        # Trọng số mới cho Bộ chấm điểm bù trừ (Stage 2 Refinement Scoring)
        w_corridor_clear=4.5,
        w_minimal_remove=4.0,
        w_voxel_entropy=2.8,
        w_prior_compensation=3.2,
        voxel_res=0.010,
        roi_half_span=0.18,
        gripper_corridor_half_width=0.042,
        gripper_finger_clearance=0.018,
        safety_margin_z=0.28,
        min_cam_elev=0.34,
        wrist_clearance_r=0.095,
        tilt_rad=0.24,
    ):
        super().__init__(
            w_info=w_info,
            w_aff=w_aff,
            w_covis=w_covis,
            w_nov=w_nov,
            w_reach=w_reach,
            w_mot=w_mot,
            safety_margin_z=safety_margin_z,
            min_cam_elev=min_cam_elev,
            wrist_clearance_r=wrist_clearance_r,
            tilt_rad=tilt_rad,
        )
        self.w_corridor_clear = float(w_corridor_clear)
        self.w_minimal_remove = float(w_minimal_remove)
        self.w_voxel_entropy = float(w_voxel_entropy)
        self.w_prior_compensation = float(w_prior_compensation)

        self.voxel_res = float(voxel_res)
        self.roi_half_span = float(roi_half_span)
        self.gripper_corridor_half_width = float(gripper_corridor_half_width)
        self.gripper_finger_clearance = float(gripper_finger_clearance)

    # =========================================================================
    # BẢO VỆ TRẦN AN TOÀN Z_SAFE TUYỆT ĐỐI CHO GIAI ĐOẠN 1 (4 NBV) & GIAI ĐOẠN 2 (3 VIEW)
    # =========================================================================
    def analyze_overview_construction(
        self,
        depth_overview,
        view_mat,
        proj_mat,
        workspace_xy_bounds=(0.10, 0.65, -0.35, 0.35),
        default_table_z=0.626,
        max_obj_height_cap=0.32,
    ):
        """
        Đo chiều cao thực tế Z_max của mọi vật thể trong vùng làm việc (không cắt trần ở 14.5cm
        như bản cũ để bắt trọn cả hộp dựng đứng hoặc tháp xếp tầng cao 18-25cm).
        Đảm bảo Z_safe = max(Z_max + safety_margin_z, Z_min + min_cam_elev) luôn cao hơn
        đỉnh vật cản cao nhất ít nhất 28cm (ngón kẹp dài 12cm vẫn cách đỉnh vật >= 16cm).
        """
        info = super().analyze_overview_construction(
            depth_overview=depth_overview,
            view_mat=view_mat,
            proj_mat=proj_mat,
            workspace_xy_bounds=workspace_xy_bounds,
            default_table_z=default_table_z,
            max_obj_height_cap=max_obj_height_cap,
        )
        pts = self.depth_to_world_points(depth_overview, view_mat, proj_mat, step=4)
        x_lo, x_hi, y_lo, y_hi = workspace_xy_bounds
        view = np.array(view_mat, dtype=np.float64).reshape(4, 4, order="F")
        cam_pos = np.linalg.inv(view)[:3, 3]
        if len(pts) > 0:
            dist_from_cam = np.linalg.norm(pts - cam_pos, axis=1)
            mask = (
                (dist_from_cam >= 0.265) &
                (pts[:, 0] >= x_lo) & (pts[:, 0] <= x_hi) &
                (pts[:, 1] >= y_lo) & (pts[:, 1] <= y_hi) &
                (pts[:, 2] >= default_table_z - 0.03) &
                (pts[:, 2] <= default_table_z + min(max_obj_height_cap, 0.21))
            )
            ws_pts = pts[mask]
            if len(ws_pts) >= 15:
                true_max_h = float(np.percentile(ws_pts[:, 2], 99.7))
                if true_max_h > info["max_height"]:
                    info["max_height"] = true_max_h
                    info["span_height"] = max(0.0, true_max_h - info["min_height"])
                    info["points"] = ws_pts

        raw_z_safe = max(
            info["max_height"] + self.safety_margin_z,
            info["min_height"] + max(self.min_cam_elev, 0.34),
        )
        info["z_safe"] = min(raw_z_safe, info["min_height"] + 0.38)
        return info

    def generate_candidates(
        self,
        construction_info,
        cluster_center,
        radii=(0.13, 0.16),
        n_azimuths=8,
        pass_num=1,
        xy_clip=(0.12, 0.56, -0.25, 0.25),
    ):
        """
        Kế thừa bộ sinh ứng viên hình cầu của V1 nhưng BẮT BUỘC 100% ứng viên
        (cả ở 4 NBV đầu lẫn 3 View mới) phải có cao độ ee_z >= z_safe để má kẹp
        và cổ tay KHÔNG BAO GIỜ chạm vào vật thể khi di chuyển giữa các NBV.
        """
        raw_cands = super().generate_candidates(
            construction_info=construction_info,
            cluster_center=cluster_center,
            radii=radii,
            n_azimuths=n_azimuths,
            pass_num=pass_num,
            xy_clip=xy_clip,
        )
        z_safe = float(construction_info["z_safe"])
        min_h = float(construction_info["min_height"])
        safe_cands = []
        for c in raw_cands:
            c_copy = dict(c)
            ex, ey, ez = c_copy["ee_pos"]
            # Tuyệt đối không cho phép tầng Slanted/Low-Peek hạ xuống dưới trần an toàn z_safe
            if ez < z_safe:
                ez = z_safe
                c_copy["ee_pos"] = [ex, ey, ez]
                c_copy["z"] = ez
            c_copy["is_low_peek"] = False
            safe_cands.append(c_copy)
        return safe_cands

    # =========================================================================
    # TRỤ CỘT 1: BẢN ĐỒ VOXEL 3D & ĐỘ BẤT ĐỊNH (VOXEL ENTROPY / UNCERTAINTY)
    # =========================================================================
    def build_fused_voxel_entropy_map(
        self,
        captured_views,
        target_center,
        default_table_z=0.626,
        z_height=0.18,
    ):
        """
        Tích hợp toàn bộ các khung hình Depth đã chụp (ví dụ: Overview + 4 NBV đầu,
        hoặc sau khi quét thêm 3 View mới) vào lưới Voxel 3D quanh mục tiêu.

        Mỗi voxel v_i lưu xác suất chiếm dụng P(v_i) in [0.05, 0.95]:
          - P(v_i) = 0.50: Unknown (Bóng râm che khuất -> Entropy cực đại = 1.0 bit)
          - P(v_i) = 0.90: Occupied (Có điểm bề mặt vật thể -> Entropy thấp)
          - P(v_i) = 0.12: Free (Tia camera đi xuyên qua -> Entropy thấp)
        """
        cx, cy = float(target_center[0]), float(target_center[1])
        z_min = float(default_table_z + 0.008)
        z_max = float(default_table_z + z_height)

        res = self.voxel_res
        half = self.roi_half_span
        nx = int(round((2.0 * half) / res))
        ny = int(round((2.0 * half) / res))
        nz = max(4, int(round((z_max - z_min) / res)))

        x_origin = cx - half
        y_origin = cy - half
        z_origin = z_min

        # Khởi tạo toàn bộ lưới ở trạng thái Unknown (p = 0.5)
        prob_grid = np.full((nx, ny, nz), 0.50, dtype=np.float32)
        all_roi_pts = []

        for v_entry in captured_views:
            depth_buf = v_entry.get("depth", None)
            view_mat = v_entry.get("view_mat", None)
            if depth_buf is None or view_mat is None:
                continue

            pts = self.depth_to_world_points(depth_buf, view_mat, self._virtual_proj, step=4)
            if len(pts) == 0:
                continue

            view = np.array(view_mat, dtype=np.float64).reshape(4, 4, order="F")
            cam_pos = np.linalg.inv(view)[:3, 3].astype(np.float32)

            # Lọc các điểm nằm trong vùng ROI quanh mục tiêu
            roi_mask = (
                (pts[:, 0] >= x_origin) & (pts[:, 0] < x_origin + nx * res) &
                (pts[:, 1] >= y_origin) & (pts[:, 1] < y_origin + ny * res) &
                (pts[:, 2] >= z_origin) & (pts[:, 2] < z_origin + nz * res)
            )
            roi_pts = pts[roi_mask]
            if len(roi_pts) > 0:
                all_roi_pts.append(roi_pts)

                # Đánh dấu các voxel Occupied
                ix = np.clip(((roi_pts[:, 0] - x_origin) / res).astype(np.int32), 0, nx - 1)
                iy = np.clip(((roi_pts[:, 1] - y_origin) / res).astype(np.int32), 0, ny - 1)
                iz = np.clip(((roi_pts[:, 2] - z_origin) / res).astype(np.int32), 0, nz - 1)
                prob_grid[ix, iy, iz] = 0.90

                # Ray-marching nhẹ dọc tia từ camera tới điểm bề mặt để giải phóng (Free) các voxel phía trước
                sample_pts = roi_pts[::3]
                for t_frac in (0.35, 0.65, 0.85):
                    free_pts = cam_pos[None, :] + t_frac * (sample_pts - cam_pos[None, :])
                    f_mask = (
                        (free_pts[:, 0] >= x_origin) & (free_pts[:, 0] < x_origin + nx * res) &
                        (free_pts[:, 1] >= y_origin) & (free_pts[:, 1] < y_origin + ny * res) &
                        (free_pts[:, 2] >= z_origin) & (free_pts[:, 2] < z_origin + nz * res)
                    )
                    fp = free_pts[f_mask]
                    if len(fp) > 0:
                        fx = np.clip(((fp[:, 0] - x_origin) / res).astype(np.int32), 0, nx - 1)
                        fy = np.clip(((fp[:, 1] - y_origin) / res).astype(np.int32), 0, ny - 1)
                        fz = np.clip(((fp[:, 2] - z_origin) / res).astype(np.int32), 0, nz - 1)
                        # Chỉ cập nhật thành Free nếu voxel đó chưa bị xác nhận là Occupied
                        unocc = prob_grid[fx, fy, fz] < 0.85
                        prob_grid[fx[unocc], fy[unocc], fz[unocc]] = 0.12

        # Tính Shannon Entropy nhị phân (đơn vị: bit, chuẩn hóa về [0, 1] với p=0.5 -> H=1.0)
        p_clip = np.clip(prob_grid, 1e-4, 1.0 - 1e-4)
        entropy_grid = -(
            p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip)
        )

        merged_pts = (
            np.vstack(all_roi_pts).astype(np.float32)
            if len(all_roi_pts) > 0
            else np.zeros((0, 3), dtype=np.float32)
        )
        mean_entropy = float(np.mean(entropy_grid))
        unknown_ratio = float(np.mean(np.abs(prob_grid - 0.50) < 0.05))

        return {
            "prob_grid": prob_grid,
            "entropy_grid": entropy_grid,
            "merged_points": merged_pts,
            "mean_entropy": mean_entropy,
            "unknown_ratio": unknown_ratio,
            "origin": (x_origin, y_origin, z_origin),
            "shape": (nx, ny, nz),
            "voxel_res": res,
            "target_center": (cx, cy, default_table_z),
        }

    # =========================================================================
    # TRỤ CỘT 2: QUÉT HÀNH LANG DỌN DẸP TỐI THIỂU & BÙ TRỪ (NẤC 2 & NẤC 3)
    # =========================================================================
    def evaluate_corridor_and_compensation(
        self,
        azimuth_rad,
        target_pos,
        voxel_map,
        fused_3d_objects=None,
        relocated_names=None,
        default_table_z=0.626,
        target_name="object",
    ):
        """
        Đánh giá một hướng tiếp cận / quan sát `azimuth_rad` dựa trên:
          1. Nấc 2 (Minimal Obstacle Removal Corridor + Human-Like Narrow-Gap Gripper Profile):
             Quét thể tích hành lang má kẹp từ hướng `azimuth_rad` đi vào `target_pos` với cơ chế
             khép gọn bàn tay khi luồn khe hẹp (`grip_descent_entry = 0.006`, rộng 7.25cm) và
             chỉ mở vừa khít (`grip_snug`) khi tới sát mục tiêu.
          2. Nấc 3 (Directional Voxel Entropy):
             Tính lượng bất định (entropy) còn sót lại dọc theo hành lang này từ 4 NBV trước.
          3. Phép bù trừ (Prior NBV Compensation):
             - Loại bỏ / phạt nặng các hướng đã thấy rõ khối vật cản cao dày đặc.
             - Thưởng cao cho hướng có số vật cản tối thiểu (0 hoặc 1 vật) hoặc luồn được bằng khép tay khe hẹp!
        """
        if fused_3d_objects is None:
            fused_3d_objects = {}
        if relocated_names is None:
            relocated_names = set()

        tx, ty = float(target_pos[0]), float(target_pos[1])
        tz = float(target_pos[2]) if len(target_pos) >= 3 else float(default_table_z + 0.015)

        gripper_profile = self.compute_narrow_gap_gripper_profile(
            target_pos=target_pos,
            azimuth_rad=azimuth_rad,
            target_name=target_name,
            voxel_map=voxel_map,
            fused_3d_objects=fused_3d_objects,
            relocated_names=relocated_names,
            default_table_z=default_table_z,
        )

        # Vector đơn vị chỉ từ mục tiêu ra phía camera / hướng tiếp cận của tay kẹp
        dir_x = math.cos(azimuth_rad)
        dir_y = math.sin(azimuth_rad)
        approach_vec = np.array([dir_x, dir_y], dtype=np.float64)
        ortho_vec = np.array([-dir_y, dir_x], dtype=np.float64)

        # 1. Kiểm tra các vật cản ngữ nghĩa (từ YOLOE / 3D Scene Fusion của 4 NBV đầu) nằm trên hành lang
        corridor_blockers = []
        overhead_blockers = []
        corridor_len = 0.165
        # Khi kích hoạt chế độ khép tay luồn khe hẹp, bề rộng hiệu dụng nửa bên thu gọn từ 4.2cm xuống ~3.65cm!
        half_w = min(self.gripper_corridor_half_width, float(gripper_profile["effective_half_width_m"]))

        for obj_name, obj_info in fused_3d_objects.items():
            if obj_name in relocated_names or obj_info is None:
                continue
            opos = obj_info.get("pos", None)
            if opos is None:
                continue
            ox, oy = float(opos[0]), float(opos[1])
            oz = float(opos[2]) if len(opos) >= 3 else float(default_table_z + 0.05)

            rel_xy = np.array([ox - tx, oy - ty], dtype=np.float64)
            dist_xy = float(np.linalg.norm(rel_xy))

            # Vật cản đè trực tiếp hoặc đứng sát vùng hạ 2 má kẹp phẳng (theo trục X: |dx| <= 7.6cm, |dy| <= 2.5cm)
            if (dist_xy < 0.062 and oz > (tz + 0.020)) or (abs(ox - tx) <= 0.076 and abs(oy - ty) <= 0.025 and oz > (tz + 0.015)):
                overhead_blockers.append(obj_name)
                corridor_blockers.append(obj_name)
                continue

            # Chiếu tọa độ vật cản lên trục hành lang tiếp cận
            proj_along = float(np.dot(rel_xy, approach_vec))
            proj_lateral = abs(float(np.dot(rel_xy, ortho_vec)))

            # Bán kính hiệu dụng của từng loại vật cản (bao gồm bộ vật thể LIBERO: milk, bottle, can, box, bowl, cup)
            obj_radius = 0.042
            if "box" in obj_name or "bowl" in obj_name or "milk" in obj_name:
                obj_radius = 0.056
            elif "teapot" in obj_name or "bottle" in obj_name:
                obj_radius = 0.048
            elif "can" in obj_name or "cup" in obj_name:
                obj_radius = 0.040

            if -0.025 <= proj_along <= corridor_len and proj_lateral <= (half_w + obj_radius * 0.68):
                if obj_name not in corridor_blockers:
                    corridor_blockers.append(obj_name)

        # Góc tiếp cận 360 độ đầy đủ
        recommended_yaw_deg = float(round(math.degrees(azimuth_rad) % 360.0, 1))
        merged_pts = voxel_map.get("merged_points", np.zeros((0, 3), dtype=np.float32))
        elev_mask = merged_pts[:, 2] > (default_table_z + 0.025) if len(merged_pts) > 0 else np.array([], dtype=bool)
        elev_pts = merged_pts[elev_mask] if len(merged_pts) > 0 else np.zeros((0, 3), dtype=np.float32)

        corridor_obstacle_pts = 0
        min_clearance_m = 0.12
        if len(elev_pts) > 0:
            rel_pts = elev_pts[:, :2] - np.array([[tx, ty]], dtype=np.float32)
            along_pts = rel_pts[:, 0] * dir_x + rel_pts[:, 1] * dir_y
            lat_pts = np.abs(-rel_pts[:, 0] * dir_y + rel_pts[:, 1] * dir_x)

            # Vùng quét của ngón kẹp (từ r=2.5cm đến r=15cm tính từ tâm mục tiêu)
            in_corridor = (along_pts >= 0.025) & (along_pts <= 0.150) & (lat_pts <= half_w)
            corridor_obstacle_pts = int(np.sum(in_corridor))

            in_front_half = (along_pts >= 0.020) & (along_pts <= 0.160)
            if np.any(in_front_half):
                min_clearance_m = float(np.min(lat_pts[in_front_half]))

        # 3. Tính Độ bất định Voxel (Directional Voxel Entropy) dọc theo hành lang này
        entropy_grid = voxel_map["entropy_grid"]
        prob_grid = voxel_map["prob_grid"]
        x0, y0, z0 = voxel_map["origin"]
        nx, ny, nz = voxel_map["shape"]
        res = voxel_map["voxel_res"]

        sample_r = np.linspace(0.02, 0.14, 7)
        sample_w = np.linspace(-half_w, half_w, 5)
        corridor_entropies = []
        corridor_occ_probs = []
        for r_val in sample_r:
            for w_val in sample_w:
                sx = tx + r_val * dir_x - w_val * dir_y
                sy = ty + r_val * dir_y + w_val * dir_x
                ix = int(np.clip((sx - x0) / res, 0, nx - 1))
                iy = int(np.clip((sy - y0) / res, 0, ny - 1))
                corridor_entropies.append(float(np.mean(entropy_grid[ix, iy, :])))
                corridor_occ_probs.append(float(np.mean(prob_grid[ix, iy, :] > 0.80)))

        directional_entropy = float(np.mean(corridor_entropies)) if corridor_entropies else 0.5
        directional_occ_density = float(np.mean(corridor_occ_probs)) if corridor_occ_probs else 0.0

        # 4. Tính Điểm khả thi gắp (Grasp Feasibility Score) & Điểm Bù Trừ (Compensation Score)
        n_blockers = len(corridor_blockers)
        pt_penalty = min(1.0, float(corridor_obstacle_pts) / 45.0)
        clearance_norm = float(np.clip(min_clearance_m / 0.050, 0.0, 1.0))
        narrow_thread_bonus = 0.08 if (n_blockers == 0 and gripper_profile["narrow_gap_threadable"]) else 0.0

        grasp_feasibility_score = float(
            np.clip(
                0.55 * (1.0 / (1.0 + 0.85 * n_blockers))
                + 0.30 * (1.0 - pt_penalty)
                + 0.15 * clearance_norm
                + narrow_thread_bonus,
                0.0,
                1.0,
            )
        )
        direct_grasp_feasible = (
            (n_blockers == 0)
            and (corridor_obstacle_pts <= 10)
            and (grasp_feasibility_score >= 0.76)
            and gripper_profile["narrow_gap_threadable"]
        )

        minimal_removal_reward = 1.0 / (1.0 + float(n_blockers))
        prior_occlusion_penalty = 0.65 * directional_occ_density + 0.35 * pt_penalty

        compensation_total_score = (
            self.w_corridor_clear * grasp_feasibility_score
            + self.w_minimal_remove * minimal_removal_reward
            + self.w_voxel_entropy * directional_entropy
            - self.w_prior_compensation * prior_occlusion_penalty
        )

        return {
            "azimuth_rad": float(azimuth_rad),
            "azimuth_deg": int(round(math.degrees(azimuth_rad))) % 360,
            "recommended_yaw_deg": recommended_yaw_deg,
            "corridor_blockers": corridor_blockers,
            "overhead_blockers": overhead_blockers,
            "blocker_count": n_blockers,
            "corridor_obstacle_pts": corridor_obstacle_pts,
            "min_clearance_m": round(min_clearance_m, 4),
            "directional_entropy": round(directional_entropy, 4),
            "directional_occ_density": round(directional_occ_density, 4),
            "grasp_feasibility_score": round(grasp_feasibility_score, 4),
            "direct_grasp_feasible": bool(direct_grasp_feasible),
            "compensation_score": round(float(compensation_total_score), 4),
            "gripper_profile": gripper_profile,
        }

    # =========================================================================
    # TRỤ CỘT 3: SINH CỐ ĐỊNH 3 VIEW MỚI (VIEW A, VIEW B, VIEW C — KHÔNG DỪNG SỚM)
    # =========================================================================
    def select_top3_refinement_views(
        self,
        construction_info,
        target_pos,
        captured_nbv_views,
        fused_3d_objects,
        current_arm_q,
        ik_solver_fn,
        robot_id,
        ee_id,
        relocated_names=None,
        arm_joints=(2, 3, 4, 5, 6, 7),
        radii=(0.125, 0.150),
        n_azimuths=12,
        xy_clip=(0.14, 0.56, -0.25, 0.25),
        default_table_z=0.626,
        table_id=1,
        plane_id=0,
        min_angular_sep_deg=28.0,
        target_name="object",
    ):
        """
        Sau khi hoàn tất 4 NBV thăm dò ban đầu (và VLM Fail-Safe nếu 4 NBV chưa thấy mục tiêu):
        1. Dựng bản đồ Voxel Entropy & Point Cloud tổng hợp từ Overview + 4 NBV đầu.
        2. Chấm điểm bù trừ (Nấc 2 Minimal Removal Corridor + Narrow-Gap Gripper + Nấc 3 Voxel Entropy)
           trên lưới ứng viên mịn (12 hướng phương vị quanh mục tiêu hoặc vùng nghi vấn VLM Fail-Safe).
        3. Lọc ra đúng 3 View mới tốt nhất và đa dạng góc tiếp cận nhất:
           [VIEW A], [VIEW B], [VIEW C].
        4. KHÔNG dừng sớm (No Early Exit): trả về đủ 3 view để robot lần lượt quét hết.
        """
        if relocated_names is None:
            relocated_names = set()

        voxel_map = self.build_fused_voxel_entropy_map(
            captured_views=captured_nbv_views,
            target_center=target_pos[:2],
            default_table_z=default_table_z,
        )

        raw_candidates = self.generate_candidates(
            construction_info=construction_info,
            cluster_center=target_pos[:2],
            radii=radii,
            n_azimuths=n_azimuths,
            pass_num=2,
            xy_clip=xy_clip,
        )

        saved_q = [float(v) for v in current_arm_q]
        scored_candidates = []

        try:
            for idx, cand in enumerate(raw_candidates):
                ee_pos = cand["ee_pos"]
                ee_orn = cand["ee_orn"]
                az = cand["azimuth"]

                for i, j_idx in enumerate(arm_joints):
                    p.resetJointState(robot_id, j_idx, saved_q[i])
                ik_q = ik_solver_fn(ee_pos, ee_orn, saved_q)
                if ik_q is None:
                    continue

                for i, j_idx in enumerate(arm_joints):
                    p.resetJointState(robot_id, j_idx, float(ik_q[i]))
                st = p.getLinkState(robot_id, ee_id)
                ik_err = float(np.linalg.norm(np.array(st[0]) - np.array(ee_pos)))
                reachability = max(0.0, 1.0 - ik_err * 20.0)
                if reachability < 0.25:
                    continue

                p.performCollisionDetection()
                cps = p.getContactPoints(bodyA=robot_id)
                collision_found = False
                for cp in cps:
                    b_id = cp[2]
                    link_a = cp[3]
                    link_b = cp[4]
                    if b_id == robot_id:
                        if abs(link_a - link_b) <= 2 or (link_a >= 11 and link_b >= 11):
                            continue
                        collision_found = True
                        break
                    if link_a <= 1 or (b_id == table_id and link_a <= 1) or b_id == plane_id:
                        continue
                    collision_found = True
                    break
                if collision_found:
                    continue

                cam_clear_m, cam_avoid_score = self._compute_camera_bracket_clearance_score(
                    ee_pos, ee_orn, construction_info, fused_3d_objects=fused_3d_objects
                )
                if cam_clear_m < 0.010:
                    continue

                grip_safe, _, grip_joint_pen = self._compute_gripper_joint_avoidance_cost(
                    robot_id, ee_id, arm_joints, saved_q, ik_q
                )
                if not grip_safe:
                    continue

                corridor_eval = self.evaluate_corridor_and_compensation(
                    azimuth_rad=az,
                    target_pos=target_pos,
                    voxel_map=voxel_map,
                    fused_3d_objects=fused_3d_objects,
                    relocated_names=relocated_names,
                    default_table_z=default_table_z,
                    target_name=target_name,
                )

                aff_gain = self._compute_virtual_affordance_gain(cand, construction_info, target_pos[:2])
                covis_gain = self._compute_viso_covisibility_gain(cand, construction_info, target_pos[:2])
                motion_cost = float(np.linalg.norm(np.array(ik_q) - np.array(saved_q))) + grip_joint_pen

                total_refinement_score = (
                    corridor_eval["compensation_score"]
                    + 1.8 * aff_gain
                    + 1.6 * covis_gain
                    + 1.0 * reachability
                    + 1.4 * cam_avoid_score
                    - 0.15 * motion_cost
                )

                scored_candidates.append({
                    "cand": cand,
                    "ik_q": list(ik_q),
                    "ee_pos": ee_pos,
                    "ee_orn": ee_orn,
                    "azimuth": az,
                    "deg": cand["deg"],
                    "refinement_score": float(total_refinement_score),
                    "corridor_eval": corridor_eval,
                    "affordance_gain": float(aff_gain),
                    "covis_gain": float(covis_gain),
                    "reachability": float(reachability),
                    "camera_clearance_m": round(cam_clear_m, 4),
                })
        finally:
            for i, j_idx in enumerate(arm_joints):
                p.resetJointState(robot_id, j_idx, saved_q[i])

        scored_candidates.sort(key=lambda item: -item["refinement_score"])

        view_labels = ["VIEW A", "VIEW B", "VIEW C"]
        selected_views = []
        min_sep_rad = math.radians(min_angular_sep_deg)

        for item in scored_candidates:
            if len(selected_views) >= 3:
                break
            az = item["azimuth"]
            too_close = False
            for prev in selected_views:
                diff = abs((az - prev["azimuth"] + math.pi) % (2.0 * math.pi) - math.pi)
                if diff < min_sep_rad:
                    too_close = True
                    break
            if not too_close:
                v_tag = view_labels[len(selected_views)]
                item_copy = dict(item)
                item_copy["view_id"] = v_tag
                item_copy["name"] = f"{v_tag} - {item['cand']['name']}"
                selected_views.append(item_copy)

        if len(selected_views) < 3:
            used_degs = {(v["deg"], round(v["ee_pos"][2], 3)) for v in selected_views}
            for item in scored_candidates:
                if len(selected_views) >= 3:
                    break
                key = (item["deg"], round(item["ee_pos"][2], 3))
                if key not in used_degs:
                    v_tag = view_labels[len(selected_views)]
                    item_copy = dict(item)
                    item_copy["view_id"] = v_tag
                    item_copy["name"] = f"{v_tag} - {item['cand']['name']}"
                    selected_views.append(item_copy)
                    used_degs.add(key)

        return selected_views, voxel_map

    # =========================================================================
    # TRỤ CỘT 4: ĐÁNH GIÁ LẠI SAU KHI QUÉT ĐỦ 3 VIEW MỚI & GHÉP ẢNH CHO VLM
    # =========================================================================
    def evaluate_scanned_refinement_views(
        self,
        scanned_refinement_views,
        all_captured_views,
        target_pos,
        fused_3d_objects,
        relocated_names=None,
        default_table_z=0.626,
        target_name="object",
    ):
        """
        Sau khi robot đã thực sự bay qua và quét đầy đủ cả 3 View mới (VIEW A, VIEW B, VIEW C)
        (KHÔNG dừng sớm):
        - Cập nhật bản đồ Voxel 3D hợp nhất từ toàn bộ (Overview + 4 NBV đầu + 3 View mới).
        - Tính toán lại chính xác số vật cản, độ thông thoáng hành lang, cấu hình khép tay luồn khe hẹp
          (`gripper_profile`) và độ bất định còn lại cho từng view trong [VIEW A, VIEW B, VIEW C].
        """
        if relocated_names is None:
            relocated_names = set()

        updated_voxel_map = self.build_fused_voxel_entropy_map(
            captured_views=all_captured_views,
            target_center=target_pos[:2],
            default_table_z=default_table_z,
        )

        evaluated_views = []
        for v_item in scanned_refinement_views:
            az = float(v_item.get("azimuth", 0.0))
            post_eval = self.evaluate_corridor_and_compensation(
                azimuth_rad=az,
                target_pos=target_pos,
                voxel_map=updated_voxel_map,
                fused_3d_objects=fused_3d_objects,
                relocated_names=relocated_names,
                default_table_z=default_table_z,
                target_name=target_name,
            )
            merged_entry = dict(v_item)
            merged_entry["post_scan_eval"] = post_eval
            evaluated_views.append(merged_entry)

        best_geo_view = None
        if evaluated_views:
            best_geo_view = max(
                evaluated_views,
                key=lambda x: (
                    1 if x["post_scan_eval"]["direct_grasp_feasible"] else 0,
                    -x["post_scan_eval"]["blocker_count"],
                    x["post_scan_eval"]["grasp_feasibility_score"],
                ),
            )

        return {
            "evaluated_views": evaluated_views,
            "updated_voxel_map": updated_voxel_map,
            "recommended_view_id": best_geo_view["view_id"] if best_geo_view else "VIEW A",
            "recommended_gripper_profile": (
                best_geo_view["post_scan_eval"]["gripper_profile"]
                if best_geo_view and "gripper_profile" in best_geo_view["post_scan_eval"]
                else self.compute_narrow_gap_gripper_profile(target_pos, 0.0, target_name=target_name, default_table_z=default_table_z)
            ),
        }

    @staticmethod
    def compose_top3_refinement_grid(evaluated_views, target_name="scissors"):
        """
        Ghép 3 bức ảnh đã chụp tại [VIEW A], [VIEW B], [VIEW C] thành 1 tấm ảnh Multi-View
        duy nhất (960x280) kèm nhãn trực quan, thông số hành lang 3D và chế độ khép tay khe hẹp.
        """
        panel_w, panel_h = 320, 280
        panels = []

        for idx in range(3):
            if idx < len(evaluated_views):
                v = evaluated_views[idx]
                vid = v.get("view_id", f"VIEW {chr(65 + idx)}")
                frame = v.get("frame", None)
                ev = v.get("post_scan_eval", v.get("corridor_eval", {}))
            else:
                vid = f"VIEW {chr(65 + idx)}"
                frame = None
                ev = {}

            if frame is None:
                img = np.zeros((240, 320, 3), dtype=np.uint8)
            else:
                img = cv2.resize(frame.copy(), (320, 240))

            canvas = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
            canvas[40:280, 0:320] = img

            direct_ok = ev.get("direct_grasp_feasible", False)
            n_blk = ev.get("blocker_count", 0)
            hdr_color = (30, 140, 40) if direct_ok else ((20, 120, 180) if n_blk <= 1 else (30, 50, 160))
            cv2.rectangle(canvas, (0, 0), (panel_w, 40), hdr_color, -1)

            yaw_deg = ev.get("recommended_yaw_deg", 0.0)
            g_score = ev.get("grasp_feasibility_score", 0.0)
            gp = ev.get("gripper_profile", {})
            g_entry = gp.get("grip_descent_entry", 0.006) * 100.0
            g_snug = gp.get("grip_snug", 0.045) * 100.0
            blks = ev.get("corridor_blockers", [])
            blk_str = "NONE (Direct)" if len(blks) == 0 else ",".join(blks[:2])

            cv2.putText(
                canvas,
                f"[{vid}] Yaw:{yaw_deg:.0f}deg | Score:{g_score:.2f}",
                (8, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"Blk({n_blk}):{blk_str} | Grip:{g_entry:.1f}->{g_snug:.1f}cm",
                (8, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (220, 255, 220),
                1,
                cv2.LINE_AA,
            )
            cv2.rectangle(canvas, (0, 0), (panel_w - 1, panel_h - 1), (200, 200, 200), 1)
            panels.append(canvas)

        grid_bgr = np.hstack(panels)
        return grid_bgr

    @staticmethod
    def build_vlm_refinement_summary_context(evaluated_views, target_name="scissors"):
        """
        Tạo chuỗi mô tả thông số hình học 3D súc tích của 3 View mới ([VIEW A], [VIEW B], [VIEW C])
        kèm chế độ khép tay luồn khe hẹp (Narrow-Gap Gripper Threading) để truyền vào VLM.
        """
        lines = [
            f"=== 3-VIEW REFINEMENT SCAN SUMMARY FOR TARGET '{target_name.upper()}' (AFTER 4 COARSE NBVs) ==="
        ]
        for v in evaluated_views:
            vid = v.get("view_id", "VIEW")
            vname = v.get("name", vid)
            ev = v.get("post_scan_eval", v.get("corridor_eval", {}))
            blks = ev.get("corridor_blockers", [])
            ov_blks = ev.get("overhead_blockers", [])
            gp = ev.get("gripper_profile", {})
            lines.append(
                f"- [{vid}] ({vname}): "
                f"ApproachYaw={ev.get('recommended_yaw_deg', 0.0):.1f} deg | "
                f"DirectGraspFeasible={ev.get('direct_grasp_feasible', False)} | "
                f"NarrowGapThread(Entry={gp.get('grip_descent_entry', 0.006)*100:.1f}cm -> Snug={gp.get('grip_snug', 0.045)*100:.1f}cm) | "
                f"GraspScore={ev.get('grasp_feasibility_score', 0.0):.2f} | "
                f"CorridorBlockers({ev.get('blocker_count', 0)})={blks} | "
                f"OverheadBlockers={ov_blks} | "
                f"ResidualVoxelEntropy={ev.get('directional_entropy', 0.0)*100.0:.1f}%"
            )
        lines.append(
            "TASK FOR VLM: Compare [VIEW A], [VIEW B], and [VIEW C] simultaneously. "
            "Select the best view that requires the MINIMUM obstacle removal before grasping the target, "
            "and specify whether any obstacle must be removed first."
        )
        return "\n".join(lines)

    # =========================================================================
    # TRỤ CỘT 5: FAIL-SAFE VLM SUY LUẬN VẬT BỊ CHE KHUẤT / ĐÈ NÉN SAU 4 COARSE NBVs
    # =========================================================================
    def analyze_4nbv_occlusion_hypotheses(
        self,
        captured_nbv_views,
        fused_3d_objects,
        relocated_names=None,
        default_table_z=0.626,
        workspace_center=(0.38, 0.00),
    ):
        """
        Khi 4 Coarse NBV chưa phát hiện được hoàn toàn mục tiêu:
        Sử dụng toàn bộ dữ liệu Depth 3D + Object Detections từ Overview + 4 NBV đầu để:
          1. Dựng bản đồ Voxel 3D toàn vùng làm việc và đo số lượng Unknown/Shadow Voxels
             (P(v) == 0.50) nằm ngay bên dưới hoặc phía sau lưng từng vật thể.
          2. Phát hiện cấu trúc xếp chồng 2 tầng (Stacked Pair, ví dụ `can` đè trên `box`)
             hoặc vật chứa úp kín (`cardboard`, `purple_obstacle`, `bowl`, `box`).
          3. Xếp hạng danh sách nghi phạm che khuất (`candidates`) kèm tọa độ vùng khuất
             tiềm năng (`shadow_pocket_pos`) để gửi sang VLM Fail-Safe phân tích!
        """
        if fused_3d_objects is None:
            fused_3d_objects = {}
        if relocated_names is None:
            relocated_names = set()

        if len(fused_3d_objects) > 0:
            xs = [float(v["pos"][0]) for k, v in fused_3d_objects.items() if k not in relocated_names and v and "pos" in v]
            ys = [float(v["pos"][1]) for k, v in fused_3d_objects.items() if k not in relocated_names and v and "pos" in v]
            cx = float(np.mean(xs)) if xs else float(workspace_center[0])
            cy = float(np.mean(ys)) if ys else float(workspace_center[1])
        else:
            cx, cy = float(workspace_center[0]), float(workspace_center[1])

        voxel_map = self.build_fused_voxel_entropy_map(
            captured_views=captured_nbv_views,
            target_center=(cx, cy),
            default_table_z=default_table_z,
            z_height=0.20,
        )
        prob_grid = voxel_map["prob_grid"]
        pts = voxel_map["merged_points"]
        x0, y0, z0 = voxel_map["origin"]
        nx, ny, nz = voxel_map["shape"]
        res = voxel_map["voxel_res"]

        candidates = []
        active_items = [
            (k, v) for k, v in fused_3d_objects.items()
            if k not in relocated_names and v is not None and v.get("pos") is not None
        ]

        for obj_name, obj_info in active_items:
            opos = obj_info["pos"]
            ox, oy = float(opos[0]), float(opos[1])
            oz = float(opos[2]) if len(opos) >= 3 else float(default_table_z + 0.045)

            # Đo đỉnh cao thực tế từ Point Cloud 4 NBV quanh vật thể này
            local_top_z = oz + 0.025
            if len(pts) > 0:
                d_pts = np.hypot(pts[:, 0] - ox, pts[:, 1] - oy)
                near_z = pts[d_pts <= 0.055, 2]
                if len(near_z) >= 5:
                    local_top_z = max(local_top_z, float(np.percentile(near_z, 96)))
            height_cm = max(1.5, (local_top_z - default_table_z) * 100.0)

            # Đếm số voxel bị che khuất (Unknown p=0.50) nằm sát sàn bàn ngay dưới / sau vật thể (bán kính 7.5cm)
            ix_lo = max(0, int((ox - 0.075 - x0) / res))
            ix_hi = min(nx, int((ox + 0.075 - x0) / res) + 1)
            iy_lo = max(0, int((oy - 0.075 - y0) / res))
            iy_hi = min(ny, int((oy + 0.075 - y0) / res) + 1)
            iz_hi = min(nz, max(2, int(0.055 / res)))  # Tầng thấp sát bàn (0 - 5.5cm) nơi mục tiêu nhỏ hay nằm ẩn

            sub_prob = prob_grid[ix_lo:ix_hi, iy_lo:iy_hi, :iz_hi]
            unknown_mask = np.abs(sub_prob - 0.50) < 0.05
            shadow_voxels = int(np.sum(unknown_mask))

            # Tâm trọng lượng của đám mây bóng tối (Shadow Pocket) quanh vật cản này
            if shadow_voxels > 0:
                ux, uy, uz = np.where(unknown_mask)
                sx_mean = float(x0 + (ix_lo + np.mean(ux) + 0.5) * res)
                sy_mean = float(y0 + (iy_lo + np.mean(uy) + 0.5) * res)
            else:
                sx_mean, sy_mean = ox, oy

            # Kiểm tra xem có vật nào khác đang xếp chồng lên đỉnh vật này không (ví dụ can đè lên box)
            stacked_upper = []
            for other_k, other_v in active_items:
                if other_k == obj_name:
                    continue
                op2 = other_v["pos"]
                oz2 = float(op2[2]) if len(op2) >= 3 else default_table_z + 0.04
                if math.hypot(float(op2[0]) - ox, float(op2[1]) - oy) <= 0.072 and oz2 > oz + 0.025:
                    stacked_upper.append(other_k)

            n_low = obj_name.lower()
            enclosure_prior = 0.0
            if any(t in n_low for t in ("cardboard", "purple", "obstacle")):
                enclosure_prior = 5.2
            elif any(t in n_low for t in ("box", "bowl")):
                enclosure_prior = 2.6
            elif any(t in n_low for t in ("milk", "teapot", "can", "bottle", "cup")):
                enclosure_prior = 1.2

            occluder_score = (
                enclosure_prior
                + 0.025 * min(shadow_voxels, 180)
                + 0.12 * min(height_cm, 18.0)
                + (2.2 if len(stacked_upper) > 0 else 0.0)
            )
            is_enclosure_or_stack = bool(
                len(stacked_upper) > 0
                or any(t in n_low for t in ("cardboard", "purple", "obstacle", "box"))
            )

            candidates.append({
                "name": obj_name,
                "label": obj_info.get("label", obj_name),
                "pos": [round(ox, 4), round(oy, 4), round(oz, 4)],
                "height_cm": round(height_cm, 1),
                "shadow_voxels": shadow_voxels,
                "shadow_pocket_pos": [round(sx_mean, 4), round(sy_mean, 4), round(default_table_z + 0.018, 4)],
                "stacked_upper": stacked_upper,
                "is_enclosure_or_stack": is_enclosure_or_stack,
                "occluder_score": round(float(occluder_score), 3),
            })

        candidates.sort(key=lambda item: -item["occluder_score"])
        return {
            "voxel_map": voxel_map,
            "candidates": candidates,
            "workspace_center": [round(cx, 4), round(cy, 4), round(default_table_z + 0.018, 4)],
        }

    @staticmethod
    def compose_4nbv_failsafe_montage(captured_nbv_views, occlusion_analysis, target_name="target"):
        """
        Ghép 6 ô chẩn đoán từ Overview + 4 Coarse NBVs + Bản đồ Shadow 3D thành 1 ảnh duy nhất
        để gửi cho VLM Fail-Safe suy luận vị trí vật bị che khuất hoặc bị đè nén!
        """
        tw, th = 320, 240
        tiles = []
        views_to_show = list(captured_nbv_views[:5])
        while len(views_to_show) < 5:
            views_to_show.append({"name": f"NBV #{len(views_to_show)}", "frame": None})

        for idx, v in enumerate(views_to_show):
            fr = v.get("frame", None)
            img = np.zeros((th, tw, 3), dtype=np.uint8) if fr is None else cv2.resize(fr.copy(), (tw, th))
            cv2.rectangle(img, (0, 0), (tw, 26), (25, 25, 65), -1)
            lbl = "Overview" if idx == 0 else f"Coarse NBV #{idx}: {v.get('name', '')}"
            cv2.putText(img, lbl[:38], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
            tiles.append(img)

        # Ô thứ 6: Bản đồ 3D Shadow / Occluder Ranking từ 4 Coarse NBVs
        diag = np.zeros((th, tw, 3), dtype=np.uint8)
        diag[:] = (22, 24, 30)
        cv2.rectangle(diag, (0, 0), (tw, 28), (140, 45, 30), -1)
        cv2.putText(
            diag,
            f"4-NBV OCCLUSION FAIL-SAFE ({target_name})",
            (6, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cands = occlusion_analysis.get("candidates", [])
        y_cursor = 50
        if len(cands) == 0:
            cv2.putText(diag, "No occluders detected.", (10, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1)
        for rank_i, c in enumerate(cands[:5], 1):
            col = (80, 220, 255) if rank_i == 1 else (200, 210, 220)
            st_txt = f" +Top:{','.join(c['stacked_upper'])}" if c["stacked_upper"] else ""
            line = f"#{rank_i} {c['name']}: H={c['height_cm']:.0f}cm Shdw={c['shadow_voxels']}{st_txt}"
            cv2.putText(diag, line[:42], (8, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.39, col, 1, cv2.LINE_AA)
            y_cursor += 34

        tiles.append(diag)
        row1 = np.hstack([tiles[0], tiles[1], tiles[2]])
        row2 = np.hstack([tiles[3], tiles[4], tiles[5]])
        return np.vstack([row1, row2])

    def run_vlm_occlusion_failsafe(
        self,
        captured_nbv_views,
        fused_3d_objects,
        target_name="target",
        relocated_names=None,
        default_table_z=0.626,
        workspace_center=(0.38, 0.00),
        save_montage_path=None,
    ):
        """
        CƠ CHẾ FAIL-SAFE VLM SAU 4 COARSE NBVs (DÀNH CHO FULL PIPELINE):
        - Được kích hoạt ngay khi kết thúc 4 NBV đầu mà mục tiêu chưa được detect hoàn toàn.
        - Tổng hợp toàn bộ hình ảnh + đám mây điểm 3D từ 4 NBV đầu, gửi vào VLM suy luận xem:
            (1) Mục tiêu có khả năng đang bị che khuất ở tọa độ nào (`hypothesized_target_pos`)?
            (2) Vật thể nào đang đè lên hoặc che chắn mục tiêu (`suspected_occluders`)?
            (3) Định hướng 3 View tinh chỉnh `[VIEW A, VIEW B, VIEW C]` xoáy thẳng vào vùng nghi vấn đó,
                và cho phép dọn vật đè nếu cả 3 View tinh chỉnh xác nhận mục tiêu bị úp/đè kín 100%!
        """
        t0 = time.time()
        occ_analysis = self.analyze_4nbv_occlusion_hypotheses(
            captured_nbv_views=captured_nbv_views,
            fused_3d_objects=fused_3d_objects,
            relocated_names=relocated_names,
            default_table_z=default_table_z,
            workspace_center=workspace_center,
        )
        montage_bgr = self.compose_4nbv_failsafe_montage(
            captured_nbv_views=captured_nbv_views,
            occlusion_analysis=occ_analysis,
            target_name=target_name,
        )
        if save_montage_path:
            try:
                cv2.imwrite(save_montage_path, montage_bgr)
            except Exception:
                pass

        cands = occ_analysis["candidates"]
        # Suy luận nền tảng từ 3D Shadow Voxel của 4 NBV (đảm bảo luôn có đáp án chính xác kể cả khi VLM timeout)
        if len(cands) > 0:
            top_c = cands[0]
            default_suspects = list(top_c["stacked_upper"]) + [top_c["name"]]
            default_hyp_pos = (
                list(top_c["pos"][:2]) + [float(default_table_z + 0.018)]
                if top_c["is_enclosure_or_stack"]
                else list(top_c["shadow_pocket_pos"])
            )
            default_mode = "ENCLOSED_OR_STACKED" if top_c["is_enclosure_or_stack"] else "BEHIND_OBSTACLE_SHADOW"
            default_unblock = bool(top_c["is_enclosure_or_stack"])
        else:
            default_suspects = []
            default_hyp_pos = list(occ_analysis["workspace_center"])
            default_mode = "NONE"
            default_unblock = False

        cand_lines = []
        for idx_c, c in enumerate(cands[:6], 1):
            cand_lines.append(
                f"  {idx_c}. '{c['name']}' at ({c['pos'][0]:.3f}, {c['pos'][1]:.3f}), "
                f"height={c['height_cm']:.1f}cm, occluded_shadow_voxels={c['shadow_voxels']}, "
                f"stacked_on_top={c['stacked_upper']}, shadow_pocket=({c['shadow_pocket_pos'][0]:.3f}, {c['shadow_pocket_pos'][1]:.3f})"
            )
        cand_summary = "\n".join(cand_lines) if cand_lines else "  (No obstacles detected)"

        prompt = (
            f"FAIL-SAFE OCCLUSION REASONING AFTER 4 COARSE NBV VIEWS:\n"
            f"The robot scanned Overview + 4 NBV viewpoints around the table, but target '{target_name}' "
            f"was NOT completely detected.\n"
            f"3D Obstacles & Shadow Volumes fused from the 4 NBV views:\n{cand_summary}\n\n"
            f"Analyze the 4 NBV images and 3D shadow metrics to infer:\n"
            f"1) Which visible object(s) most likely cover, stack over, or block line-of-sight to '{target_name}'?\n"
            f"   (If a small object is stacked on top of a larger box, list top-first e.g. [\"can\", \"box\"]).\n"
            f"2) Is '{target_name}' likely ENCLOSED_OR_STACKED underneath an object, or in a BEHIND_OBSTACLE_SHADOW pocket?\n"
            f"3) Provide the 2D table coordinates [x, y] where the next 3 refinement views should focus.\n"
            f"Reply ONLY valid JSON:\n"
            f'{{"suspected_occluders":["<name>",...],"occlusion_mode":"ENCLOSED_OR_STACKED"|"BEHIND_OBSTACLE_SHADOW",'
            f'"hypothesized_xy":[<float>,<float>],"unblock_recommended":true|false,"reasoning":"<concise explanation>"}}'
        )

        parsed = None
        backend_used = "4NBV-3D-Voxel-Shadow-Engine"
        ok_jpg, buf = cv2.imencode(".jpg", cv2.resize(montage_bgr, (480, 320)), [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        b64_img = base64.b64encode(buf.tobytes()).decode("utf-8") if ok_jpg else ""

        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if api_key and b64_img:
            try:
                payload = {
                    "model": os.environ.get("VLM_API_MODEL", "gpt-4o-mini"),
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                        ],
                    }],
                    "temperature": 0.1,
                    "max_tokens": 180,
                }
                req = urllib.request.Request(
                    os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                )
                with urllib.request.urlopen(req, timeout=15.0) as resp:
                    raw_txt = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
                    s_i, e_i = raw_txt.find("{"), raw_txt.rfind("}")
                    if s_i != -1 and e_i > s_i:
                        parsed = json.loads(raw_txt[s_i : e_i + 1])
                        backend_used = "Cloud-VLM-FailSafe"
            except Exception:
                parsed = None

        if parsed is None and b64_img:
            try:
                ollama_payload = {
                    "model": os.environ.get("OLLAMA_VLM_MODEL", "qwen2.5vl:7b"),
                    "prompt": prompt,
                    "images": [b64_img],
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.1, "num_predict": 160},
                }
                req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/generate",
                    data=json.dumps(ollama_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    raw_txt = json.loads(resp.read().decode("utf-8")).get("response", "")
                    s_i, e_i = raw_txt.find("{"), raw_txt.rfind("}")
                    if s_i != -1 and e_i > s_i:
                        parsed = json.loads(raw_txt[s_i : e_i + 1])
                        backend_used = "Local-Ollama-VLM-FailSafe"
            except Exception:
                parsed = None

        valid_names = {c["name"] for c in cands}
        suspected = list(default_suspects)
        hyp_pos = list(default_hyp_pos)
        occ_mode = default_mode
        unblock_rec = default_unblock
        reason_txt = (
            f"4-NBV Voxel Shadow Fail-Safe: '{suspected}' tạo vùng khuất lớn nhất "
            f"({cands[0]['shadow_voxels']} shadow voxels, cao {cands[0]['height_cm']:.1f}cm) tại ({hyp_pos[0]:.3f}, {hyp_pos[1]:.3f})."
            if len(cands) > 0
            else "Không phát hiện vật cản che khuất khả dĩ từ 4 NBV."
        )

        if isinstance(parsed, dict):
            raw_sus = parsed.get("suspected_occluders", [])
            if isinstance(raw_sus, list):
                filtered_sus = [str(x) for x in raw_sus if str(x) in valid_names]
                if len(filtered_sus) > 0:
                    # Đảm bảo thứ tự từ trên xuống nếu vật nghi vấn có vật khác đè lên đỉnh!
                    ordered_sus = []
                    for s_name in filtered_sus:
                        c_match = next((c for c in cands if c["name"] == s_name), None)
                        if c_match:
                            for up_k in c_match["stacked_upper"]:
                                if up_k not in ordered_sus:
                                    ordered_sus.append(up_k)
                        if s_name not in ordered_sus:
                            ordered_sus.append(s_name)
                    suspected = ordered_sus

            raw_xy = parsed.get("hypothesized_xy", None)
            if isinstance(raw_xy, (list, tuple)) and len(raw_xy) >= 2:
                try:
                    hx, hy = float(raw_xy[0]), float(raw_xy[1])
                    if 0.14 <= hx <= 0.62 and -0.28 <= hy <= 0.28:
                        hyp_pos = [hx, hy, float(default_table_z + 0.018)]
                except Exception:
                    pass
            elif len(suspected) > 0:
                lead_c = next((c for c in cands if c["name"] == suspected[-1]), None)
                if lead_c is not None:
                    hyp_pos = (
                        list(lead_c["pos"][:2]) + [float(default_table_z + 0.018)]
                        if lead_c["is_enclosure_or_stack"]
                        else list(lead_c["shadow_pocket_pos"])
                    )

            if str(parsed.get("occlusion_mode", "")) in ("ENCLOSED_OR_STACKED", "BEHIND_OBSTACLE_SHADOW"):
                occ_mode = str(parsed["occlusion_mode"])
            if isinstance(parsed.get("unblock_recommended", None), bool):
                unblock_rec = bool(parsed["unblock_recommended"]) or default_unblock
            if parsed.get("reasoning"):
                reason_txt = str(parsed["reasoning"])

        return {
            "failsafe_triggered": True,
            "backend": backend_used,
            "latency_s": round(time.time() - t0, 2),
            "suspected_occluders": suspected,
            "occlusion_mode": occ_mode,
            "hypothesized_target_pos": hyp_pos,
            "unblock_recommended": unblock_rec,
            "reasoning": reason_txt,
            "candidates": cands,
            "montage_bgr": montage_bgr,
        }
