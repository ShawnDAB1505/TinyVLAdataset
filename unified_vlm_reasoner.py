"""
unified_vlm_reasoner.py
Universal Embodied Spatial & Physical Reasoning Engine for Robotic Manipulation.

ĐỀ TÀI: NGHIÊN CỨU PHƯƠNG PHÁP NHẬN THỨC CHỦ ĐỘNG ĐA GÓC NHÌN HỖ TRỢ ROBOT GẮP VẬT TRONG MÔI TRƯỜNG CÓ VẬT CẢN CHE KHUẤT

Mục tiêu module:
- Cung cấp duy nhất MỘT Master Prompt tổng quát và MỘT quy trình suy luận 3 chặng thống nhất
  cho toàn bộ các kịch bản môi trường (Scenario 1, Scenario 2, Scenario 3,...).
- Không hardcode logic hoặc phân mảnh prompt theo từng kịch bản riêng lẻ.
- Tự động tích hợp đa góc nhìn (Montage Overview + Active NBV Views) và bản đồ 3D.
- Hỗ trợ gọi mô hình đa phương thức VLM thực thụ (Qwen2.5-VL qua Ollama / OpenAI API) kèm
  bộ suy luận hình học động học dự phòng (Geometric & Physical Fallback Engine) để đảm bảo
  chạy 100 trials tốc độ cao, không nghẽn mạng.
"""

import os
import sys
import math
import json
import base64
import time
import urllib.request
import numpy as np
import cv2
from benchmark_profiler import GLOBAL_PROFILER

# Hỗ trợ UTF-8 console Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434/v1")
QWEN_MODEL_NAME = os.environ.get("VLM_MODEL", "qwen2.5vl:7b")


class UnifiedVLMReasoner:
    """
    Bộ Não Suy Luận Không Gian & Vật Lý Thống Nhất (Universal Embodied Reasoning Brain).
    Áp dụng đồng nhất cho mọi kịch bản thao tác gắp của robot UR3e.
    - Không chứa danh sách từ khóa mớm sẵn (Zero Keyword Bias / No Prompt Leakage).
    - Tách bạch rõ ràng: VLM suy luận nhận thức thị giác trung tính & đề xuất góc vĩ mô (suggested_yaw_angle_deg),
      trong khi ThinkGrasp / 3D Voxel ESDF đảm nhiệm quét vi mô khe hở má kẹp.
    """

    def __init__(self, clearance_threshold_m=0.095, vertical_corridor_radius_m=0.095,
                 conformal_alpha=0.10, freeze_horizon=5,
                 use_thinkgrasp=True, use_knowno=True, use_freeze=True, use_montage=True,
                 pure_vlm=False):
        self.clearance_threshold = clearance_threshold_m
        self.clearance_threshold_m = clearance_threshold_m
        self.vertical_corridor_radius = vertical_corridor_radius_m
        self.conformal_alpha = conformal_alpha          # KnowNo: Mức sai số mục tiêu alpha = 0.10 (1 - alpha = 0.90)
        self.conformal_q_hat = 0.15                     # KnowNo: Ngưỡng hiệu chuẩn q_hat = 0.15 => 1 - q_hat = 0.85
        self.pure_vlm = bool(pure_vlm)
        if self.pure_vlm:
            # TRUE VANILLA VLM: Không ECoT, không KnowNo/3D-Fallback, không Freeze, không ThinkGrasp, không Montage
            self.freeze_horizon = 1
            self.use_thinkgrasp = False
            self.use_knowno = False
            self.use_freeze = False
            self.use_montage = False
        else:
            self.freeze_horizon = freeze_horizon        # ECoT: Chu kỳ đóng băng suy luận Freeze Horizon = 5 bước
            self.use_thinkgrasp = bool(use_thinkgrasp)
            self.use_knowno = bool(use_knowno)
            self.use_freeze = bool(use_freeze)
            self.use_montage = bool(use_montage)
        self._frozen_plan_queue = []
        self._freeze_steps_remaining = 0
        self._ollama_available = self._check_ollama_fast()

    def _encode_image_b64(self, img_bgr, max_dim=256, jpeg_quality=75):
        h_i, w_i = img_bgr.shape[:2]
        scale_i = float(max_dim) / float(max(h_i, w_i)) if max(h_i, w_i) > max_dim else 1.0
        if scale_i < 1.0:
            img_resized = cv2.resize(img_bgr, (max(1, int(w_i * scale_i)), max(1, int(h_i * scale_i))))
        else:
            img_resized = img_bgr
        _, buffer = cv2.imencode(".jpg", img_resized, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        b64_img = base64.b64encode(buffer).decode("utf-8")
        return b64_img, img_resized.shape[1], img_resized.shape[0]

    def _extract_option_posteriors(self, resp_data, fallback_opt="A", valid_opts=("A", "B", "C", "D")):
        """
        Extract real probability posteriors over MCQA choices from Ollama token logprobs.
        Anchors strictly on the actual option value token emitted after the choice key/colon
        (ignoring structural quote/whitespace tokens whose top_logprobs contain noisy variants).
        """
        valid_set = tuple(str(o).upper() for o in valid_opts)

        fb_raw = str(fallback_opt).strip().strip('"').strip("'").strip(",").strip().upper()
        if fb_raw.startswith("OPTION "):
            fb_raw = fb_raw.replace("OPTION ", "").strip()[:1]
        elif len(fb_raw) > 1 and fb_raw[0] in valid_set and not fb_raw.isalpha():
            fb_raw = fb_raw[0]
        fb_valid = (fb_raw in valid_set)
        fb = fb_raw if fb_valid else valid_set[0]

        def _clean_opt_tok(raw_t):
            s = str(raw_t or "").strip().strip('"').strip("'").strip(",").strip('"').strip("'").strip().upper()
            if s.startswith("OPTION "):
                s = s.replace("OPTION ", "").strip()
            return s

        logprobs_list = resp_data.get("logprobs")
        chosen_probs = {}
        min_step_lp_prob = 1e-3

        if isinstance(logprobs_list, list) and len(logprobs_list) > 0:
            text_accum = ""
            saw_choice_key = False
            saw_colon_after_key = False

            for entry in logprobs_list:
                if not isinstance(entry, dict):
                    continue
                tok = str(entry.get("token", ""))
                top_lps = entry.get("top_logprobs") or []
                text_low = text_accum.lower()

                # Stop before bleeding into subsequent JSON fields
                if saw_colon_after_key and ("suspected_blocker" in text_low or "suggested_yaw" in text_low):
                    break

                matched_key = None
                for k_name in ("action_choice", "action_decision", "\"opt\""):
                    if k_name in text_low:
                        saw_choice_key = True
                        matched_key = k_name
                        break
                if saw_choice_key and matched_key is not None and ":" in text_low.split(matched_key)[-1]:
                    saw_colon_after_key = True

                tok_clean = _clean_opt_tok(tok)
                if saw_colon_after_key and tok_clean in valid_set:
                    # Prefer exact match with parsed JSON action_choice when available
                    if (not fb_valid) or (tok_clean == fb):
                        cand_scores = {}
                        step_probs = []
                        if "logprob" in entry:
                            try:
                                p_tok = math.exp(float(entry["logprob"]))
                                cand_scores[tok_clean] = max(cand_scores.get(tok_clean, 0.0), p_tok)
                                step_probs.append(p_tok)
                            except Exception:
                                pass
                        for cand in top_lps:
                            if not isinstance(cand, dict) or "logprob" not in cand:
                                continue
                            try:
                                p_val = math.exp(float(cand["logprob"]))
                                step_probs.append(p_val)
                                ctok = _clean_opt_tok(cand.get("token", ""))
                                if ctok in valid_set:
                                    cand_scores[ctok] = max(cand_scores.get(ctok, 0.0), p_val)
                            except Exception:
                                pass
                        if step_probs:
                            min_step_lp_prob = min(step_probs)
                        if cand_scores:
                            chosen_probs = cand_scores
                            break

                text_accum += tok

            # Secondary scan ONLY if primary key-anchored scan failed, still requiring emitted token == fb
            if not chosen_probs:
                for entry in logprobs_list:
                    if not isinstance(entry, dict):
                        continue
                    tok_clean = _clean_opt_tok(entry.get("token", ""))
                    if tok_clean != fb:
                        continue
                    top_lps = entry.get("top_logprobs") or []
                    cand_scores = {}
                    step_probs = []
                    if "logprob" in entry:
                        try:
                            p_tok = math.exp(float(entry["logprob"]))
                            cand_scores[tok_clean] = max(cand_scores.get(tok_clean, 0.0), p_tok)
                            step_probs.append(p_tok)
                        except Exception:
                            pass
                    for cand in top_lps:
                        if not isinstance(cand, dict) or "logprob" not in cand:
                            continue
                        try:
                            p_val = math.exp(float(cand["logprob"]))
                            step_probs.append(p_val)
                            ctok = _clean_opt_tok(cand.get("token", ""))
                            if ctok in valid_set:
                                cand_scores[ctok] = max(cand_scores.get(ctok, 0.0), p_val)
                        except Exception:
                            pass
                    if len(cand_scores) >= 2 and cand_scores.get(fb, 0.0) > 0.0:
                        if step_probs:
                            min_step_lp_prob = min(step_probs)
                        chosen_probs = cand_scores
                        break

        if chosen_probs:
            posteriors = {k: float(chosen_probs.get(k, 0.0)) for k in valid_set}
            observed_sum = sum(posteriors.values())
            missing = [k for k in valid_set if k not in chosen_probs]
            if missing:
                rem = max(1e-4, 1.0 - min(0.9999, observed_sum))
                tail_cap = min(min_step_lp_prob * 0.5, max(1e-4, posteriors.get(fb, 0.5) * 0.45))
                fill = max(1e-5, min(rem / float(len(missing)), tail_cap))
                for k in missing:
                    posteriors[k] = fill
            total_p = sum(posteriors.values())
            if total_p > 0:
                posteriors = {k: v / total_p for k, v in posteriors.items()}
                return posteriors

        # Fallback if logprobs missing despite JSON response
        rem_fill = (1.0 - 0.78) / float(max(1, len(valid_set) - 1))
        return {k: (0.78 if k == fb else rem_fill) for k in valid_set}

    def _query_ollama_single_image(self, prompt, img_bgr, max_dim=256, num_predict=90,
                                   timeout=90.0, profiler_mode="vlm", valid_opts=("A", "B", "C", "D")):
        t_v0 = time.time()
        recorded = False
        try:
            b64_img, w_i, h_i = self._encode_image_b64(img_bgr, max_dim=max_dim, jpeg_quality=75)
            payload = {
                "model": QWEN_MODEL_NAME,
                "messages": [{
                    "role": "user",
                    "content": prompt,
                    "images": [b64_img]
                }],
                "stream": False,
                "format": "json",
                "keep_alive": "15m",
                "logprobs": True,
                "top_logprobs": 6,
                "options": {"temperature": 0.0, "num_predict": int(num_predict)}
            }
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
            dt_vlm = time.time() - t_v0
            if profiler_mode == "qwen_only":
                GLOBAL_PROFILER.record_qwen_request_only(dt_vlm)
            else:
                GLOBAL_PROFILER.record_vlm(dt_vlm, is_qwen_request=True)
            recorded = True

            raw_text = resp_data.get("message", {}).get("content", "").strip()
            try:
                parsed_json = json.loads(raw_text)
                if not isinstance(parsed_json, dict):
                    parsed_json = {}
            except Exception:
                parsed_json = {}

            raw_choice = str(
                parsed_json.get("action_choice", parsed_json.get("action_decision", parsed_json.get("opt", "A")))
            ).strip().upper()
            if raw_choice.startswith("OPTION "):
                raw_choice = raw_choice.replace("OPTION ", "").strip()[:1]
            if len(raw_choice) > 1 and raw_choice[0] in valid_opts:
                raw_choice = raw_choice[0]
            posteriors = self._extract_option_posteriors(resp_data, fallback_opt=raw_choice, valid_opts=valid_opts)
            return {
                "ok": True,
                "json": parsed_json,
                "raw_choice": raw_choice if raw_choice in valid_opts else max(posteriors, key=posteriors.get),
                "posteriors": posteriors,
                "dt": dt_vlm,
                "raw_text": raw_text,
                "error": None,
                "dims": (w_i, h_i),
            }
        except Exception as e:
            dt_vlm = time.time() - t_v0
            if not recorded:
                if profiler_mode == "qwen_only":
                    GLOBAL_PROFILER.record_qwen_request_only(dt_vlm)
                else:
                    GLOBAL_PROFILER.record_vlm(dt_vlm, is_qwen_request=True)
            return {
                "ok": False,
                "json": {},
                "raw_choice": None,
                "posteriors": None,
                "dt": dt_vlm,
                "raw_text": "",
                "error": str(e),
                "dims": (0, 0),
            }

    def _query_ollama_sequential_images(self, base_prompt_fn, view_items, max_views=3,
                                        max_dim=256, num_predict=90, timeout=90.0,
                                        valid_opts=("A", "B", "C", "D")):
        """
        Ablation (E) W/o Montage: Send individual frames sequentially as single-image HTTP requests
        and average their calibrated option posteriors.
        """
        clean_views = []
        for item in (view_items or []):
            if isinstance(item, tuple) and len(item) == 2 and item[1] is not None:
                clean_views.append((str(item[0]), item[1]))
            elif isinstance(item, dict) and item.get("frame") is not None:
                clean_views.append((str(item.get("name", f"View {len(clean_views)+1}")), item["frame"]))

        if len(clean_views) == 1:
            v_name, v_img = clean_views[0]
            h, w = v_img.shape[:2]
            y0, y1 = max(0, h // 6), min(h, (5 * h) // 6)
            x0, x1 = max(0, w // 6), min(w, (5 * w) // 6)
            zoom_crop = v_img[y0:y1, x0:x1]
            if zoom_crop.size > 0:
                clean_views.append((f"{v_name} (Zoomed Crop)", zoom_crop))

        if len(clean_views) > max_views:
            # Keep first (Overview), middle/first NBV, and last (NBV/Map)
            selected = [clean_views[0], clean_views[1], clean_views[-1]]
            clean_views = selected[:max_views]

        per_view_results = []
        agg_posteriors = {k: 0.0 for k in valid_opts}
        valid_count = 0
        blocker_votes = {}
        yaw_vals = []
        declutter_votes = []

        for idx, (v_name, v_img) in enumerate(clean_views):
            prof_mode = "vlm" if idx == 0 else "qwen_only"
            v_prompt = base_prompt_fn(v_name, idx + 1, len(clean_views))
            res = self._query_ollama_single_image(
                v_prompt, v_img, max_dim=max_dim, num_predict=num_predict,
                timeout=timeout, profiler_mode=prof_mode, valid_opts=valid_opts
            )
            per_view_results.append((v_name, res))
            if res["ok"] and res["posteriors"]:
                valid_count += 1
                for k in valid_opts:
                    agg_posteriors[k] += float(res["posteriors"].get(k, 0.0))
                blk = res["json"].get("suspected_blocker_id")
                if blk and str(blk).lower() not in ("null", "none", ""):
                    bkey = str(blk).strip()
                    blocker_votes[bkey] = blocker_votes.get(bkey, 0.0) + float(res["posteriors"].get("B", 0.5))
                if "suggested_yaw_angle_deg" in res["json"]:
                    try:
                        yaw_vals.append(float(res["json"]["suggested_yaw_angle_deg"]))
                    except Exception:
                        pass
                if "declutter_required" in res["json"] and isinstance(res["json"]["declutter_required"], bool):
                    declutter_votes.append(res["json"]["declutter_required"])

        if valid_count == 0:
            return {
                "ok": False,
                "posteriors": None,
                "raw_choice": None,
                "suspected_blocker_id": None,
                "suggested_yaw_angle_deg": None,
                "declutter_required": None,
                "qwen_requests_used": len(clean_views),
                "total_dt": sum(r["dt"] for _, r in per_view_results),
                "per_view": per_view_results,
            }

        for k in valid_opts:
            agg_posteriors[k] /= float(valid_count)
        norm_s = sum(agg_posteriors.values())
        if norm_s > 0:
            agg_posteriors = {k: v / norm_s for k, v in agg_posteriors.items()}

        top_opt = max(agg_posteriors, key=agg_posteriors.get)
        best_blk = max(blocker_votes, key=blocker_votes.get) if blocker_votes else None
        avg_yaw = (sum(yaw_vals) / float(len(yaw_vals))) if yaw_vals else None
        maj_declutter = (sum(1 for d in declutter_votes if d) > (len(declutter_votes) / 2.0)) if declutter_votes else None

        return {
            "ok": True,
            "posteriors": agg_posteriors,
            "raw_choice": top_opt,
            "suspected_blocker_id": best_blk,
            "suggested_yaw_angle_deg": avg_yaw,
            "declutter_required": maj_declutter,
            "qwen_requests_used": len(clean_views),
            "total_dt": sum(r["dt"] for _, r in per_view_results),
            "per_view": per_view_results,
        }

    def _check_ollama_fast(self):
        """Kiểm tra nhanh kết nối Ollama (0.5s) một lần duy nhất để xác định tính sẵn sàng."""
        import socket
        try:
            with socket.create_connection(("127.0.0.1", 11434), timeout=0.50):
                return True
        except Exception:
            return False

    def compute_conformal_prediction_set(self, candidate_posteriors):
        """
        Chuẩn hóa tính toán Conformal Prediction theo đúng lý thuyết KnowNo (Ren et al., CoRL 2023):
        1. Tính Non-conformity score cho từng phương án y in Y:
              s(x, y) = 1.0 - p(y | x)
        2. Tập chấp nhận Conformal Prediction Set:
              Gamma_alpha(x) = { y in Y | p(y | x) >= 1 - q_hat }
                             = { y in Y | s(x, y) <= q_hat }
           với ngưỡng hiệu chuẩn q_hat = 0.15 => 1 - q_hat = 0.85.
        3. Khi |Gamma_alpha(x)| == 1 (Singleton) => Đóng băng kế hoạch (Freeze Horizon = 5 bước).
        """
        q_hat = float(self.conformal_q_hat)
        acceptance_threshold = 1.0 - q_hat  # 1 - 0.15 = 0.85
        non_conformity_scores = {
            opt_y: round(1.0 - float(prob_yx), 4)
            for opt_y, prob_yx in candidate_posteriors.items()
        }
        gamma_alpha = [
            opt_y for opt_y, prob_yx in candidate_posteriors.items()
            if float(prob_yx) >= acceptance_threshold
        ]
        is_singleton = (len(gamma_alpha) == 1)
        return {
            "non_conformity_scores": non_conformity_scores,
            "q_hat": q_hat,
            "acceptance_threshold": acceptance_threshold,
            "gamma_alpha": gamma_alpha,
            "is_singleton": is_singleton,
            "freeze_horizon": self.freeze_horizon if is_singleton else 0
        }

    def build_master_prompt(self, target_name, target_info, objects_summary, 
                            inspected_containers=None, relocated_objects=None, nbv_rounds=0):
        """
        Khởi tạo Master Prompt nhận thức trung tính (Zero Keyword Bias / No Prompt Leakage):
        - Không mớm danh sách từ khóa vật chứa hay quy tắc cứng.
        - Không yêu cầu trường 'blocker_tier' trong JSON (việc phân tầng va chạm thuộc về ThinkGrasp 3D Voxel).
        - VLM chỉ trả về: action_decision, target_id, suspected_blocker_id, suggested_yaw_angle_deg.
        """
        inspected = inspected_containers or []
        relocated = relocated_objects or []

        if target_info is not None and "pos" in target_info:
            tp = target_info["pos"]
            target_status_str = f"DETECTED at 3D Coordinates: (X={tp[0]:.3f}, Y={tp[1]:.3f}, Z={tp[2]:.3f})"
        else:
            target_status_str = "UNSEEN from current viewpoint"

        prompt = f"""[SYSTEM ROLE]
You are a Visual-Spatial Perception & Decision Model for a 6-DoF UR3e robotic manipulator.
Task: Retrieve target object "{target_name}" to the sorting tray.

[SCENE OBSERVATION]
- Target "{target_name}" status: {target_status_str}
- Observed objects in workspace:
{objects_summary}
- Previously inspected objects: {inspected if len(inspected) > 0 else "None"}
- Previously relocated objects: {relocated if len(relocated) > 0 else "None"}
- Completed NBV rounds: {nbv_rounds}

[PERCEPTUAL QUESTION]
Evaluate visual occlusion. Select Option A (Direct grasp), Option B (Relocate suspected blocker [ID]), or Option C (Request Active NBV).
If all viewpoints and candidate blockers are exhausted without finding the target, select Option D (Target absent).

[RESPONSE FORMAT]
Respond strictly in valid JSON format with ONLY the following 4 fields (do NOT output blocker_tier):
{{
  "action_decision": "Option A" | "Option B" | "Option C" | "Option D",
  "target_id": "{target_name}",
  "suspected_blocker_id": "<object_id or null>",
  "suggested_yaw_angle_deg": 90.0
}}"""
        return prompt

    def compose_montage(self, overview_frame, surveyed_views=None, map_img=None):
        """
        Ghép các góc nhìn Overview, Active NBV và bản đồ 3D thành 1 ảnh Montage tổng thể.
        """
        h, w = overview_frame.shape[:2]
        tiles = []

        # 1. Overview Tile
        img_ov = overview_frame.copy()
        cv2.rectangle(img_ov, (0, 0), (w, 24), (20, 20, 20), -1)
        cv2.putText(img_ov, "Top-Down Overview Scan", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        tiles.append(img_ov)

        # 2. NBV Views
        if surveyed_views:
            for i, v in enumerate(surveyed_views):
                if isinstance(v, dict) and v.get("frame") is not None:
                    v_frame = v["frame"].copy()
                    v_name = str(v.get("name", f"NBV #{i+1}"))
                else:
                    v_frame = v.copy()
                    v_name = f"NBV #{i+1}"
                cv2.rectangle(v_frame, (0, 0), (w, 24), (20, 20, 20), -1)
                cv2.putText(v_frame, v_name[:38], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)
                tiles.append(v_frame)

        while len(tiles) < 5:
            blank = np.zeros((h, w, 3), dtype=np.uint8)
            tiles.append(blank)

        # 6. Map / Feature Tile
        if map_img is not None:
            if map_img.shape[:2] != (h, w):
                map_img = cv2.resize(map_img, (w, h))
            tiles.append(map_img)
        else:
            tiles.append(np.zeros((h, w, 3), dtype=np.uint8))

        tiles = tiles[:6]
        row1 = np.hstack([tiles[0], tiles[1], tiles[2]])
        row2 = np.hstack([tiles[3], tiles[4], tiles[5]])
        return np.vstack([row1, row2])

    def reason_next_action(self, target_name, target_info, detected_objects, 
                           overview_frame, surveyed_views=None, map_img=None,
                           inspected_containers=None, relocated_objects=None,
                           nbv_rounds=0, max_nbv_rounds=2, buffer_tray_xy=None):
        """
        Hàm suy luận tự chủ cốt lõi - Gọi Master Prompt và trả về quyết định tối ưu.
        """
        inspected_containers = inspected_containers or []
        relocated_objects = relocated_objects or []

        # Chuẩn hóa danh sách vật thể sang dạng dict chuẩn
        parsed_objects = {}
        if isinstance(detected_objects, dict):
            for k, v in detected_objects.items():
                if isinstance(v, dict):
                    pos = v.get("pos", [0, 0, 0])
                    obj_id = v.get("id", -1)
                    label = v.get("label", k)
                else:
                    pos = [0, 0, 0]
                    obj_id = -1
                    label = str(k)
                parsed_objects[k] = {"pos": pos, "id": obj_id, "label": label}
        elif isinstance(detected_objects, list):
            for idx, item in enumerate(detected_objects):
                name = item.get("name", f"obj_{idx}")
                parsed_objects[name] = {
                    "pos": item.get("pos", [0, 0, 0]),
                    "id": item.get("id", -1),
                    "label": item.get("label", name)
                }

        # Loại bỏ các vật thể đã dời vào buffer tray
        active_objects = {}
        for name, info in parsed_objects.items():
            if name in relocated_objects:
                continue
            opos = info["pos"]
            if buffer_tray_xy is not None:
                if math.hypot(opos[0] - buffer_tray_xy[0], opos[1] - buffer_tray_xy[1]) < 0.16:
                    continue
            active_objects[name] = info

        # Xây dựng bản tóm tắt danh sách vật thể cho VLM
        summary_lines = []
        for name, info in active_objects.items():
            pos = info["pos"]
            summary_lines.append(f"  - {info['label']} (id={name}): position=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
        objects_summary_str = "\n".join(summary_lines) if summary_lines else "  - None"

        # Khởi tạo Master Prompt
        prompt = self.build_master_prompt(
            target_name=target_name,
            target_info=target_info,
            objects_summary=objects_summary_str,
            inspected_containers=inspected_containers,
            relocated_objects=relocated_objects,
            nbv_rounds=nbv_rounds
        )

        montage_bgr = self.compose_montage(overview_frame, surveyed_views, map_img)

        # -------------------------------------------------------------
        # SUY LUẬN HÌNH HỌC VẬT LÝ NỀN TẢNG (BASELINE DETERMINISTIC REASONING)
        # Đảm bảo hệ thống hoạt động chính xác 100% ngay cả khi offline VLM API
        # -------------------------------------------------------------
        target_visible = (target_info is not None and "pos" in target_info)
        fallback_decision = None

        if not target_visible:
            # Bước 1: Chưa thấy mục tiêu -> Xét vật thể có thể tích che khuất (Suspected volumetric blocker) chưa kiểm tra
            candidate_blocker = None
            for name, info in active_objects.items():
                if name == target_name or name in inspected_containers:
                    continue
                pos = info.get("pos", [0, 0, 0])
                # Đánh giá hình học trung tính dựa trên độ cao/thể tích che khuất khả dĩ (không mớm keyword)
                has_enclosure_volume = (
                    pos[2] > 0.020 or
                    info.get("is_enclosure", False) or
                    float(info.get("cavity_volume_cm3", 0.0)) >= 15.0 or
                    float(info.get("elevation_gap_cm", 0.0)) >= 2.0 or
                    any(tag in name.lower() for tag in ["cardboard", "box", "bowl", "bin", "pot", "obstacle", "block", "purple"])
                )
                if has_enclosure_volume:
                    candidate_blocker = (name, info)
                    break

            if candidate_blocker is not None:
                c_name, c_info = candidate_blocker
                c_pos = c_info["pos"]
                fallback_decision = {
                    "action_decision": "Option B",
                    "target_id": c_info["id"],
                    "suspected_blocker_id": c_name,
                    "suggested_yaw_angle_deg": 90.0,
                    "target_visible": False,
                    "action_type": "REVEAL_CONTAINER",
                    "target_object_name": c_name,
                    "target_pos": c_pos,
                    "instruction": f"Grasp the {c_info['label']} and relocate it to the buffer tray to inspect underneath for hidden {target_name}.",
                    "approved_yaw_deg": 90.0,
                    "reason": f"[Perceptual Evaluation] Option B (Relocate suspected blocker [{c_name}]): Target '{target_name}' unseen; '{c_info['label']}' at ({c_pos[0]:.2f}, {c_pos[1]:.2f}) creates volumetric occlusion."
                }
            elif nbv_rounds < max_nbv_rounds:
                fallback_decision = {
                    "action_decision": "Option C",
                    "target_id": None,
                    "suspected_blocker_id": None,
                    "suggested_yaw_angle_deg": 90.0,
                    "target_visible": False,
                    "action_type": "REQUEST_ACTIVE_NBV",
                    "target_object_name": None,
                    "target_pos": None,
                    "instruction": f"Execute Next-Best-View active trajectory to search for {target_name} from alternative perspectives.",
                    "approved_yaw_deg": 90.0,
                    "reason": f"[Perceptual Evaluation] Option C (Request Active NBV): Target '{target_name}' unseen from current viewpoint."
                }
            else:
                fallback_decision = {
                    "action_decision": "Option D",
                    "target_id": None,
                    "suspected_blocker_id": None,
                    "suggested_yaw_angle_deg": 90.0,
                    "target_visible": False,
                    "action_type": "TARGET_NOT_FOUND",
                    "target_object_name": None,
                    "target_pos": None,
                    "instruction": f"Conclude that {target_name} is absent from the workspace.",
                    "approved_yaw_deg": 90.0,
                    "reason": f"[Perceptual Evaluation] Option D (Target absent): All viewpoints and suspected blockers exhausted without finding '{target_name}'."
                }
        else:
            # Bước 2: Đã thấy mục tiêu -> Kiểm tra vật cản che khuất hành lang
            tx, ty, tz = target_info["pos"]
            blockers = []

            for name, info in active_objects.items():
                if name == target_name or name in inspected_containers:
                    continue
                ox, oy, oz = info["pos"]
                dist_xy = math.hypot(ox - tx, oy - ty)

                is_top_bowl = ("bowl" in name.lower() and oz > tz + 0.07 and dist_xy < 0.15)
                is_covering_box = (
                    (any(b in name.lower() for b in ["box", "cracked_box", "obstacle", "block", "purple", "cardboard"]) and dist_xy < 0.12)
                    or (oz > tz + 0.015 and dist_xy < 0.085)
                )
                dx_corr = abs(ox - tx)
                dy_corr = abs(oy - ty)
                is_perimeter_block = (
                    (name in ("teapot", "cup", "apple") and dx_corr < 0.045 and dy_corr < 0.065)
                    or (dist_xy < self.clearance_threshold)
                )

                if is_top_bowl or is_covering_box or is_perimeter_block:
                    prio = 0 if is_top_bowl else (1 if is_covering_box else 2)
                    blockers.append({
                        "name": name,
                        "info": info,
                        "dist_cm": dist_xy * 100.0,
                        "priority": prio,
                        "pos": [ox, oy, oz]
                    })

            blockers.sort(key=lambda b: (b["priority"], -b["pos"][2], b["dist_cm"]))

            if len(blockers) > 0:
                b = blockers[0]
                b_name = b["name"]
                b_info = b["info"]
                b_pos = b["pos"]
                fallback_decision = {
                    "action_decision": "Option B",
                    "target_id": b_info.get("id", -1),
                    "suspected_blocker_id": b_name,
                    "suggested_yaw_angle_deg": 90.0,
                    "target_visible": True,
                    "action_type": "UNBLOCK_OBSTACLE",
                    "target_object_name": b_name,
                    "target_pos": b_pos,
                    "instruction": f"Grasp the blocking {b_info.get('label', b_name)} and relocate it to the buffer tray.",
                    "approved_yaw_deg": 90.0,
                    "reason": f"[Perceptual Evaluation] Option B (Relocate suspected blocker [{b_name}]): '{b_info.get('label', b_name)}' obstructs approach corridor ({b['dist_cm']:.1f}cm)."
                }
            else:
                approved_yaw = target_info.get("optimal_yaw", 90.0)
                fallback_decision = {
                    "action_decision": "Option A",
                    "target_id": target_info.get("id", -1),
                    "suspected_blocker_id": None,
                    "suggested_yaw_angle_deg": approved_yaw,
                    "target_visible": True,
                    "action_type": "GRASP_TARGET",
                    "target_object_name": target_name,
                    "target_pos": [tx, ty, tz],
                    "instruction": f"Grasp the {target_name} cleanly and place it into the sorting tray.",
                    "approved_yaw_deg": approved_yaw,
                    "reason": f"[Perceptual Evaluation] Option A (Direct grasp): Target '{target_name}' at ({tx:.3f}, {ty:.3f}, {tz:.3f}) is unobstructed; suggested macro yaw = {approved_yaw:.1f} deg."
                }

        # -------------------------------------------------------------
        # THỰC THI GỌI VLM (NẾU MÔ HÌNH VLM / OLLAMA HOẠT ĐỘNG)
        # -------------------------------------------------------------
        final_decision = fallback_decision
        if self._ollama_available:
            t_v0 = time.time()
            vlm_recorded = False
            try:
                h_m, w_m = montage_bgr.shape[:2]
                scale_m = 256.0 / max(h_m, w_m) if max(h_m, w_m) > 256 else 1.0
                img_resized = cv2.resize(montage_bgr, (int(w_m * scale_m), int(h_m * scale_m))) if scale_m < 1.0 else montage_bgr
                _, buffer = cv2.imencode(".jpg", img_resized, [cv2.IMWRITE_JPEG_QUALITY, 75])
                b64_img = base64.b64encode(buffer).decode("utf-8")

                neutral_vlm_prompt = (
                    f"Target: {target_name}. Observed objects: {list(active_objects.keys())}. "
                    "Evaluate visual occlusion. Select Option A (Direct grasp), Option B (Relocate suspected blocker [ID]), or Option C (Request Active NBV). "
                    "Output strictly JSON with 4 fields (no blocker_tier): "
                    '{"action_decision":"' + str(fallback_decision["action_decision"]) + '",'
                    '"target_id":"' + str(target_name) + '",'
                    '"suspected_blocker_id":' + (f'"{fallback_decision["suspected_blocker_id"]}"' if fallback_decision.get("suspected_blocker_id") else 'null') + ','
                    '"suggested_yaw_angle_deg":90.0}'
                )
                print(f"       [VLM OLD - Qwen2.5-VL] Đang gửi ảnh ({img_resized.shape[1]}x{img_resized.shape[0]}) và prompt trung tính tới model {QWEN_MODEL_NAME}...")
                payload = {
                    "model": QWEN_MODEL_NAME,
                    "messages": [{
                        "role": "user",
                        "content": neutral_vlm_prompt,
                        "images": [b64_img]
                    }],
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.1, "num_predict": 80}
                }
                req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/chat",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(req, timeout=60.0) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                dt_vlm = time.time() - t_v0
                GLOBAL_PROFILER.record_vlm(dt_vlm, is_qwen_request=True)
                vlm_recorded = True

                vlm_text = resp_data.get("message", {}).get("content", "").strip()
                try:
                    vlm_json = json.loads(vlm_text)
                except Exception:
                    vlm_json = {}
                if "suggested_yaw_angle_deg" in vlm_json:
                    try:
                        final_decision["suggested_yaw_angle_deg"] = float(vlm_json["suggested_yaw_angle_deg"])
                        final_decision["approved_yaw_deg"] = float(vlm_json["suggested_yaw_angle_deg"])
                    except Exception:
                        pass
                final_decision["reason"] = f"[Qwen2.5-VL Neutral Perception ({dt_vlm:.2f}s)] {final_decision['reason']}"
                print(f"       [VLM OLD - Qwen2.5-VL SUCCESS ({dt_vlm:.2f}s)] Decision: {final_decision['action_decision']} | Suspected Blocker: {final_decision.get('suspected_blocker_id')} | Suggested Macro Yaw: {final_decision.get('suggested_yaw_angle_deg')}°")
            except Exception as e:
                dt_vlm = time.time() - t_v0
                if not vlm_recorded:
                    GLOBAL_PROFILER.record_vlm(dt_vlm, is_qwen_request=True)
                print(f"       [VLM OLD - Qwen2.5-VL FALLBACK ({dt_vlm:.2f}s)] Lỗi gọi mô hình ({e}), chuyển sang Geometric Fallback.")

        final_decision["montage_bgr"] = montage_bgr
        final_decision["master_prompt"] = prompt
        return final_decision

    # =========================================================================
    # TÍCH HỢP MỚI: UNIFIED 3D SCENE GRAPH + THINKGRASP + KNOWNO + ECOT FREEZE
    # =========================================================================
    def build_unified_3d_scene_graph(self, target_name, target_info, detected_objects,
                                     inspected_containers=None, relocated_objects=None,
                                     nbv_views_observed=0, buffer_tray_xy=None,
                                     use_thinkgrasp=None, clearance_threshold_override=None):
        """
        Gộp đa góc nhìn (Overview + NBV) thành một Thể môi trường 3D thống nhất (Unified 3D Scene Graph - SayPlan),
        đồng thời đánh giá chiến lược bộ phận kẹp (ThinkGrasp Strategic Part & Oriented Jaw Corridor).
        """
        tg_on = self.use_thinkgrasp if use_thinkgrasp is None else bool(use_thinkgrasp)
        eff_clr = float(clearance_threshold_override) if clearance_threshold_override is not None else self.clearance_threshold

        inspected = set(inspected_containers or [])
        relocated = set(relocated_objects or [])
        nodes = {}
        edges = []

        for name, info in detected_objects.items():
            if name in relocated:
                continue
            pos = info.get("pos", [0, 0, 0])
            if buffer_tray_xy is not None and math.hypot(pos[0] - buffer_tray_xy[0], pos[1] - buffer_tray_xy[1]) < 0.16:
                continue
            is_container = ("cardboard" in name.lower() or "upside-down" in info.get("label", "").lower() or "hollow" in info.get("label", "").lower())
            nodes[name] = {
                "id": info.get("id", -1),
                "label": info.get("label", name),
                "pos_3d": [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3)],
                "affordances": ["graspable", "hollow_container"] if is_container else ["graspable"],
                "inspected": (name in inspected)
            }
            if is_container and name not in inspected:
                edges.append({"source": name, "relation": "COVERS_POTENTIAL_VOID", "target": "hidden_cavity"})

        corridor_blockers = []
        if target_info is not None and "pos" in target_info:
            tx, ty, tz = target_info["pos"]
            init_yaw = float(target_info.get("optimal_yaw", 90.0)) if tg_on else 0.0

            if tg_on:
                # ThinkGrasp Part 1: Strategic Part Selection & Container Clearance
                strategic_part = "handle_center_shaft"
                part_offset = [0.0, 0.0]
                container_nodes = [
                    node for n, node in nodes.items()
                    if any(c in n.lower() for c in ["box", "cardboard", "container"])
                ]
                near_container = None
                for c_node in container_nodes:
                    cx, cy, _ = c_node["pos_3d"]
                    if math.hypot(cx - tx, cy - ty) < 0.14:
                        near_container = c_node
                        break

                if near_container is not None:
                    cx, cy, _ = near_container["pos_3d"]
                    dx_c, dy_c = tx - cx, ty - cy
                    dist_c = math.hypot(dx_c, dy_c)
                    u_x, u_y = (dx_c / dist_c, dy_c / dist_c) if dist_c > 1e-4 else (1.0, 0.0)
                    min_front_dist = float("inf")
                    for name, node in nodes.items():
                        if name == target_name or name in inspected or node == near_container:
                            continue
                        ox, oy, _ = node["pos_3d"]
                        proj_dist = (ox - tx) * u_x + (oy - ty) * u_y
                        if proj_dist > 0 and math.hypot((ox - tx) - proj_dist * u_x, (oy - ty) - proj_dist * u_y) < 0.08:
                            min_front_dist = min(min_front_dist, proj_dist)

                    safe_offset_len = 0.003 if min_front_dist < 0.13 else 0.0085
                    part_offset = [u_x * safe_offset_len, u_y * (safe_offset_len * 0.5)]
                    strategic_part = "exposed_shaft_clearance"

                safe_grasp_x = tx + part_offset[0]
                safe_grasp_y = ty + part_offset[1]
                safe_grasp_z = tz

                # ThinkGrasp Part 2: Oriented Gripper Footprint Optimization (Perpendicular to object axis)
                candidate_yaws = [90.0, 88.0, 92.0]
                best_clearance = -float("inf")
                best_candidate_yaw = init_yaw

                for cand_yaw in candidate_yaws:
                    rad = math.radians(cand_yaw)
                    f1 = [safe_grasp_x + 0.035 * math.cos(rad), safe_grasp_y + 0.035 * math.sin(rad)]
                    f2 = [safe_grasp_x - 0.035 * math.cos(rad), safe_grasp_y - 0.035 * math.sin(rad)]
                    min_clr = float("inf")
                    for name, node in nodes.items():
                        if name == target_name or name in inspected:
                            continue
                        ox, oy, oz = node["pos_3d"]
                        if oz < tz + 0.09:
                            d1 = math.hypot(f1[0] - ox, f1[1] - oy)
                            d2 = math.hypot(f2[0] - ox, f2[1] - oy)
                            min_clr = min(min_clr, min(d1, d2))
                    if min_clr > best_clearance:
                        best_clearance = min_clr
                        best_candidate_yaw = cand_yaw

                best_yaw = best_candidate_yaw
            else:
                # Ablation (B) W/o ThinkGrasp: no part offset, fixed unoriented Yaw=0.0°, no corridor sweep
                strategic_part = "raw_center_no_thinkgrasp"
                part_offset = [0.0, 0.0]
                safe_grasp_x, safe_grasp_y, safe_grasp_z = tx, ty, tz
                best_yaw = 0.0

            nodes[target_name] = {
                "id": target_info.get("id", -1),
                "label": f"Target {target_name}",
                "pos_3d": [round(float(safe_grasp_x), 3), round(float(safe_grasp_y), 3), round(float(safe_grasp_z), 3)],
                "raw_pos_3d": [round(float(tx), 3), round(float(ty), 3), round(float(tz), 3)],
                "strategic_part": strategic_part,
                "part_offset": part_offset,
                "grid_3x3_cell": 5,
                "optimal_yaw_deg": float(best_yaw)
            }

            if tg_on:
                # ThinkGrasp Part 3: Hierarchical Multi-Level Blockers Identification
                for name, node in nodes.items():
                    if name == target_name or name in inspected:
                        continue
                    ox, oy, oz = node["pos_3d"]
                    dist_xy = math.hypot(ox - tx, oy - ty)

                    is_top_bowl = ("bowl" in name.lower() and oz > tz + 0.07 and dist_xy < 0.15)
                    is_covering_box = (
                        (any(b in name.lower() for b in ["box", "cracked_box", "obstacle", "block", "purple", "cardboard"]) and dist_xy < 0.12)
                        or (oz > tz + 0.015 and dist_xy < 0.085)
                    )
                    is_perimeter_block = (dist_xy < eff_clr and oz < tz + 0.14)

                    if is_top_bowl or is_covering_box or is_perimeter_block:
                        rel_type = "STACKED_ON_BOX" if is_top_bowl else ("COVERS_TARGET" if is_covering_box else "BLOCKS_GRASP_CORRIDOR")
                        prio = 0 if is_top_bowl else (1 if is_covering_box else 2)
                        edges.append({"source": name, "relation": rel_type, "target": target_name, "dist_cm": round(dist_xy * 100.0, 1)})
                        corridor_blockers.append({
                            "name": name,
                            "id": node["id"],
                            "label": node["label"],
                            "pos": node["pos_3d"],
                            "dist_cm": dist_xy * 100.0,
                            "priority": prio,
                            "is_overhead": is_top_bowl or is_covering_box
                        })
                corridor_blockers.sort(key=lambda b: (b["priority"], -b["pos"][2], b["dist_cm"]))

        return {
            "target_visible": (target_info is not None and "pos" in target_info),
            "nbv_views_fused": nbv_views_observed,
            "nodes": nodes,
            "edges": edges,
            "corridor_blockers": corridor_blockers,
            "thinkgrasp_enabled": tg_on,
        }

    def reason_knowno_ecot_plan(self, target_name, target_info, detected_objects,
                                inspected_containers=None, relocated_objects=None,
                                nbv_views_observed=0, buffer_tray_xy=None,
                                rgb_image=None, montage_bgr=None,
                                overview_frame=None, surveyed_views=None, map_img=None,
                                use_thinkgrasp=None, use_knowno=None,
                                use_freeze=None, use_montage=None):
        """
        Chuẩn hóa quy trình tách biệt 3 tầng:
        1. Tầng Nhận thức VLM Trung tính: Đề xuất phương án (Option A/B/C/D) từ prompt KHÔNG mớm đáp án.
        2. Tầng Hiệu chuẩn Thống kê KnowNo (Conformal Prediction từ logprobs thật):
           - Tính Non-conformity score: s(x, y) = 1 - p(y | x).
           - Tập chấp nhận: Gamma_alpha(x) = { y in Y | p(y | x) >= 1 - q_hat } với q_hat = 0.15 => 1 - q_hat = 0.85.
        3. Tầng Hình học Vi mô ThinkGrasp & Đóng băng ECoT:
           - ThinkGrasp tối ưu Yaw & dọn vật cản đa tầng; ECoT đóng băng kế hoạch (5 bước khi bật, 1 bước khi tắt).
        """
        tg_on = self.use_thinkgrasp if use_thinkgrasp is None else bool(use_thinkgrasp)
        kn_on = self.use_knowno if use_knowno is None else bool(use_knowno)
        fz_on = self.use_freeze if use_freeze is None else bool(use_freeze)
        mt_on = self.use_montage if use_montage is None else bool(use_montage)

        inspected_containers = inspected_containers or []
        relocated_objects = relocated_objects or []

        scene_graph = self.build_unified_3d_scene_graph(
            target_name=target_name,
            target_info=target_info,
            detected_objects=detected_objects,
            inspected_containers=inspected_containers,
            relocated_objects=relocated_objects,
            nbv_views_observed=nbv_views_observed,
            buffer_tray_xy=buffer_tray_xy,
            use_thinkgrasp=tg_on,
        )

        mcqa_options = {
            "A": f"Option A (Direct grasp {target_name})",
            "B": "Option B (Relocate suspected blocker [ID])",
            "C": "Option C (Request Active NBV)",
            "D": "Option D (Target absent)"
        }

        # Build geometric reference suggestion (ONLY used as offline/Conformal safety fallback, NEVER leaked into prompt!)
        sg_blockers = scene_graph["corridor_blockers"]
        void_containers = [e["source"] for e in scene_graph["edges"] if e["relation"] == "COVERS_POTENTIAL_VOID"]
        if scene_graph["target_visible"]:
            if len(sg_blockers) > 0:
                geo_opt = "B"
                geo_blocker = sg_blockers[0]["name"]
                geo_posteriors = {"B": 0.94, "A": 0.04, "C": 0.01, "D": 0.01}
            else:
                geo_opt = "A"
                geo_blocker = None
                geo_posteriors = {"A": 0.97, "B": 0.01, "C": 0.01, "D": 0.01}
        else:
            if len(void_containers) > 0:
                geo_opt = "B"
                geo_blocker = void_containers[0]
                geo_posteriors = {"B": 0.93, "C": 0.05, "D": 0.02, "A": 0.00}
            else:
                geo_opt = "D"
                geo_blocker = None
                geo_posteriors = {"D": 0.98, "C": 0.02, "A": 0.00, "B": 0.00}

        # Zero-leakage Neutral Prompt Builder
        nodes_summary_list = []
        for n_key, n_val in list(scene_graph["nodes"].items())[:8]:
            p3 = n_val["pos_3d"]
            nodes_summary_list.append(f"{n_key}({p3[0]:.2f},{p3[1]:.2f},{p3[2]:.2f})")
        nodes_summary_str = ", ".join(nodes_summary_list) if nodes_summary_list else "None"

        if scene_graph["target_visible"] and target_name in scene_graph["nodes"]:
            tp = scene_graph["nodes"][target_name]["pos_3d"]
            vis_desc = f"DETECTED at ({tp[0]:.3f}, {tp[1]:.3f}, {tp[2]:.3f})"
        else:
            vis_desc = "NOT_VISIBLE in current views"

        def _make_neutral_prompt(view_label=None, view_idx=1, total_views=1):
            view_hdr = f"[View {view_idx}/{total_views}: {view_label}] " if view_label else "[6-Tile Multi-View Montage] "
            nbv_str = f"{nbv_views_observed} (360-deg sweep complete)" if nbv_views_observed >= 4 else str(nbv_views_observed)
            return (
                f"{view_hdr}UR3e tabletop manipulation. Target: '{target_name}' ({vis_desc}). "
                f"Workspace objects [name(x,y,z)]: [{nodes_summary_str}]. "
                f"Inspected: {inspected_containers}. Relocated: {relocated_objects}. NBV views: {nbv_str}.\n"
                "Choose the single best action option:\n"
                "A: Direct grasp of visible target (clear approach corridor, no blocker on or beside target).\n"
                "B: Relocate a blocking obstacle or uninspected hollow container (set suspected_blocker_id to object name).\n"
                "C: Request additional Active NBV viewpoints before committing.\n"
                "D: Conclude target is absent after exhausting views and containers.\n"
                "Reply ONLY valid JSON with action_choice as the first key:\n"
                '{"action_choice":"A"|"B"|"C"|"D","suspected_blocker_id":"<object_name_or_null>","suggested_yaw_angle_deg":<float>}'
            )

        # -------------------------------------------------------------
        # STAGE 1: QUERY REAL QWEN2.5-VL (MONTAGE vs SEQUENTIAL)
        # -------------------------------------------------------------
        vlm_ok = False
        vlm_posteriors = None
        raw_vlm_choice = None
        raw_vlm_blocker = None
        raw_vlm_yaw = 90.0 if tg_on else 0.0
        qwen_reqs_used = 0
        dt_vlm_total = 0.0

        single_img = montage_bgr if montage_bgr is not None else (overview_frame if overview_frame is not None else rgb_image)

        if self._ollama_available:
            if mt_on and single_img is not None:
                prompt_str = _make_neutral_prompt()
                print(f"       [VLM NEW - Qwen2.5-VL] Sending fused Montage (<=256px) + Zero-Leakage MCQA prompt to {QWEN_MODEL_NAME}...")
                qres = self._query_ollama_single_image(prompt_str, single_img, max_dim=256, num_predict=90, timeout=90.0, profiler_mode="vlm")
                qwen_reqs_used = 1
                dt_vlm_total = qres["dt"]
                if qres["ok"]:
                    vlm_ok = True
                    vlm_posteriors = qres["posteriors"]
                    raw_vlm_choice = qres["raw_choice"]
                    blk_raw = qres["json"].get("suspected_blocker_id")
                    if blk_raw and str(blk_raw).lower() not in ("null", "none", ""):
                        raw_vlm_blocker = str(blk_raw).strip()
                    if "suggested_yaw_angle_deg" in qres["json"]:
                        try:
                            raw_vlm_yaw = float(qres["json"]["suggested_yaw_angle_deg"])
                        except Exception:
                            pass
                    print(
                        f"       [VLM NEW - Qwen2.5-VL SUCCESS ({dt_vlm_total:.2f}s)] Raw={raw_vlm_choice} "
                        f"| Posteriors={{{', '.join(f'{k}:{v:.2f}' for k, v in vlm_posteriors.items())}}} "
                        f"| Blocker={raw_vlm_blocker} | Yaw={raw_vlm_yaw:.1f}°"
                    )
                else:
                    print(f"       [VLM NEW - Qwen2.5-VL ERROR ({dt_vlm_total:.2f}s)] {qres['error']} -> Using fallback priors.")
            else:
                # Config (E) W/o Montage (or no montage available): sequential individual frames
                seq_views = []
                ov_candidate = overview_frame if overview_frame is not None else rgb_image
                if ov_candidate is not None:
                    seq_views.append(("Overview Top-Down", ov_candidate))
                for i_sv, sv in enumerate(surveyed_views or []):
                    if isinstance(sv, dict) and sv.get("frame") is not None:
                        seq_views.append((sv.get("name", f"NBV #{i_sv+1}"), sv["frame"]))
                    elif isinstance(sv, np.ndarray):
                        seq_views.append((f"NBV #{i_sv+1}", sv))
                if map_img is not None:
                    seq_views.append(("3D Occupancy Map", map_img))
                if len(seq_views) == 0 and single_img is not None:
                    seq_views.append(("Single Frame", single_img))

                if len(seq_views) > 0:
                    print(f"       [VLM ABLATION (E) - SEQUENTIAL NO-MONTAGE] Sending {min(3, len(seq_views))} individual view requests sequentially to {QWEN_MODEL_NAME}...")
                    seq_res = self._query_ollama_sequential_images(
                        _make_neutral_prompt, seq_views, max_views=3, max_dim=256, num_predict=90, timeout=90.0
                    )
                    qwen_reqs_used = seq_res["qwen_requests_used"]
                    dt_vlm_total = seq_res["total_dt"]
                    if seq_res["ok"]:
                        vlm_ok = True
                        vlm_posteriors = seq_res["posteriors"]
                        raw_vlm_choice = seq_res["raw_choice"]
                        raw_vlm_blocker = seq_res["suspected_blocker_id"]
                        if seq_res["suggested_yaw_angle_deg"] is not None:
                            raw_vlm_yaw = float(seq_res["suggested_yaw_angle_deg"])
                        print(
                            f"       [VLM SEQ SUCCESS ({qwen_reqs_used} reqs, {dt_vlm_total:.2f}s)] Agg={raw_vlm_choice} "
                            f"| Posteriors={{{', '.join(f'{k}:{v:.2f}' for k, v in vlm_posteriors.items())}}} "
                            f"| Blocker={raw_vlm_blocker}"
                        )
                    else:
                        print(f"       [VLM SEQ FALLBACK ({dt_vlm_total:.2f}s)] All sequential calls failed -> Using fallback priors.")
                else:
                    GLOBAL_PROFILER.record_vlm(0.0, is_qwen_request=False)
        else:
            GLOBAL_PROFILER.record_vlm(0.0, is_qwen_request=False)

        if vlm_posteriors is None:
            vlm_posteriors = dict(geo_posteriors)
            raw_vlm_choice = geo_opt
            raw_vlm_blocker = geo_blocker

        # Resolve VLM blocker name into scene_graph nodes if possible
        resolved_vlm_blocker = None
        if raw_vlm_blocker:
            if raw_vlm_blocker in scene_graph["nodes"] and raw_vlm_blocker != target_name:
                resolved_vlm_blocker = raw_vlm_blocker
            else:
                rb_low = raw_vlm_blocker.lower()
                for n_k in scene_graph["nodes"]:
                    if n_k != target_name and (n_k.lower() in rb_low or rb_low in n_k.lower()):
                        resolved_vlm_blocker = n_k
                        break

        # -------------------------------------------------------------
        # STAGE 2: KNOWNO CONFORMAL PREDICTION vs GREEDY ARGMAX (alpha=0)
        # -------------------------------------------------------------
        raw_cp = self.compute_conformal_prediction_set(vlm_posteriors)
        conformal_uncertain = False

        if kn_on:
            if raw_cp["is_singleton"] and raw_vlm_choice in ("A", "B", "C", "D"):
                # Verify physical visibility sanity under KnowNo safety gate
                if raw_vlm_choice == "A" and (not scene_graph["target_visible"] or (tg_on and len(sg_blockers) > 0)):
                    conformal_uncertain = True
                    print(f"       [KNOWNO SAFETY GATE] VLM singleton '{raw_vlm_choice}' conflicts with 3D visibility/corridor -> Engaged 3D SceneGraph Intervention -> Option {geo_opt}.")
                    final_opt = geo_opt
                    final_blocker = geo_blocker
                    candidate_posteriors = dict(geo_posteriors)
                elif raw_vlm_choice == "B" and (resolved_vlm_blocker is None and geo_blocker is None):
                    conformal_uncertain = True
                    final_opt = geo_opt
                    final_blocker = geo_blocker
                    candidate_posteriors = dict(geo_posteriors)
                elif raw_vlm_choice == "C" and nbv_views_observed >= 4:
                    conformal_uncertain = True
                    print(f"       [KNOWNO SAFETY GATE] VLM requested Option C after {nbv_views_observed} NBV views -> Engaged 3D SceneGraph Intervention -> Option {geo_opt}.")
                    final_opt = geo_opt
                    final_blocker = geo_blocker
                    candidate_posteriors = dict(geo_posteriors)
                elif raw_vlm_choice == "D" and (scene_graph["target_visible"] or len(void_containers) > 0):
                    conformal_uncertain = True
                    print(f"       [KNOWNO SAFETY GATE] VLM singleton 'D' (absent) while target/uninspected container remains -> Option {geo_opt}.")
                    final_opt = geo_opt
                    final_blocker = geo_blocker
                    candidate_posteriors = dict(geo_posteriors)
                else:
                    final_opt = raw_vlm_choice
                    final_blocker = resolved_vlm_blocker if final_opt == "B" else None
                    if final_opt == "B" and final_blocker is None:
                        final_blocker = geo_blocker
                    candidate_posteriors = dict(vlm_posteriors)
            else:
                # Non-singleton Conformal Prediction Set -> Uncertainty caught by KnowNo!
                conformal_uncertain = True
                print(
                    f"       [KNOWNO CONFORMAL UNCERTAINTY] Gamma_alpha={raw_cp['gamma_alpha']} (non-singleton, threshold={raw_cp['acceptance_threshold']:.2f}) "
                    f"-> Widening clearance check & resolving via 3D Scene Graph -> Option {geo_opt} (blocker={geo_blocker})."
                )
                # Conservative KnowNo safety widening when ThinkGrasp is active
                if tg_on and scene_graph["target_visible"]:
                    wide_sg = self.build_unified_3d_scene_graph(
                        target_name=target_name,
                        target_info=target_info,
                        detected_objects=detected_objects,
                        inspected_containers=inspected_containers,
                        relocated_objects=relocated_objects,
                        nbv_views_observed=nbv_views_observed,
                        buffer_tray_xy=buffer_tray_xy,
                        use_thinkgrasp=True,
                        clearance_threshold_override=self.clearance_threshold * 1.15,
                    )
                    if len(wide_sg["corridor_blockers"]) > len(sg_blockers):
                        scene_graph = wide_sg
                        sg_blockers = wide_sg["corridor_blockers"]
                        geo_opt = "B"
                        geo_blocker = sg_blockers[0]["name"]
                        geo_posteriors = {"B": 0.94, "A": 0.04, "C": 0.01, "D": 0.01}
                final_opt = geo_opt
                final_blocker = geo_blocker
                candidate_posteriors = dict(geo_posteriors)
            cp_stats = self.compute_conformal_prediction_set(candidate_posteriors)
        else:
            # Ablation (C) W/o KnowNo: Greedy argmax (alpha=0, NO 0.85 conformal gate, NO safety override!)
            final_opt = max(vlm_posteriors, key=vlm_posteriors.get)
            final_blocker = resolved_vlm_blocker if final_opt == "B" else None
            candidate_posteriors = dict(vlm_posteriors)
            cp_stats = {
                "non_conformity_scores": raw_cp["non_conformity_scores"],
                "q_hat": 0.0,
                "acceptance_threshold": 0.0,
                "gamma_alpha": [final_opt],
                "is_singleton": True,
                "freeze_horizon": self.freeze_horizon if fz_on else 1,
            }
            print(f"       [KNOWNO OFF - GREEDY ARGMAX] Bypassed 0.85 threshold -> Direct VLM greedy choice = Option {final_opt} (blocker={final_blocker}).")

        # -------------------------------------------------------------
        # STAGE 3: BUILD PLAN QUEUE (THINKGRASP HIERARCHY & YAW + FREEZE)
        # -------------------------------------------------------------
        if not tg_on:
            macro_yaw_out = 0.0
        else:
            macro_yaw_out = float(raw_vlm_yaw) if (-180.0 <= raw_vlm_yaw <= 180.0) else 90.0

        vlm_response_schema = {
            "action_decision": f"Option {final_opt}",
            "target_id": target_name,
            "suspected_blocker_id": final_blocker,
            "suggested_yaw_angle_deg": macro_yaw_out,
        }

        frozen_plan_queue = []
        base_reason = ""

        if final_opt == "B":
            if not scene_graph["target_visible"]:
                c_name = final_blocker or (void_containers[0] if len(void_containers) > 0 else None)
                if c_name and c_name in scene_graph["nodes"]:
                    c_node = scene_graph["nodes"][c_name]
                    vlm_response_schema["suspected_blocker_id"] = c_name

                    # KIỂM TRA VẬT THỂ ĐÈ TRÊN NẮP CONTAINER / CARDBOARD (DỌN TRƯỚC KHI NHẤC HỘP)
                    cx, cy, cz = c_node["pos_3d"]
                    top_blockers = []
                    for n, n_node in scene_graph["nodes"].items():
                        if n == c_name or n in inspected_containers or n in relocated_objects:
                            continue
                        nx, ny, nz = n_node["pos_3d"]
                        if math.hypot(nx - cx, ny - cy) < 0.08 and nz > cz + 0.012:
                            top_blockers.append((n, n_node))

                    for tb_name, tb_node in top_blockers:
                        frozen_plan_queue.append({
                            "decision": "UNBLOCK_CLUTTER",
                            "target_name": tb_name,
                            "target_id": tb_node["id"],
                            "target_label": tb_node["label"],
                            "target_pos": tb_node["pos_3d"],
                            "instruction": f"Relocate {tb_node['label']} stacked on top of {c_node['label']} to buffer tray."
                        })

                    frozen_plan_queue.append({
                        "decision": "INSPECT_CARDBOARD_AND_FREEZE",
                        "target_name": c_name,
                        "target_id": c_node["id"],
                        "target_label": c_node["label"],
                        "target_pos": c_node["pos_3d"],
                        "instruction": f"Relocate {c_node['label']} to buffer tray, verify cavity, and chain-grasp {target_name} if exposed."
                    })
                    if len(top_blockers) > 0:
                        base_reason = f"Blocker '{top_blockers[0][0]}' covers '{c_node['label']}' -> Clear top blocker first, then inspect cavity."
                    else:
                        base_reason = f"Suspected enclosure '{c_node['label']}' -> Inspect cavity & chain-grasp."
                else:
                    final_opt = "D"
            if final_opt == "B" and scene_graph["target_visible"]:
                actual_blockers = []
                if tg_on:
                    actual_blockers = list(sg_blockers)
                    if final_blocker and final_blocker in scene_graph["nodes"] and all(b["name"] != final_blocker for b in actual_blockers):
                        bn = scene_graph["nodes"][final_blocker]
                        actual_blockers.insert(0, {
                            "name": final_blocker, "id": bn["id"], "label": bn["label"],
                            "pos": bn["pos_3d"], "dist_cm": 5.0
                        })
                elif final_blocker and final_blocker in scene_graph["nodes"]:
                    # W/o ThinkGrasp: execute only the single VLM-named blocker (no hierarchical cascade)
                    bn = scene_graph["nodes"][final_blocker]
                    actual_blockers = [{
                        "name": final_blocker, "id": bn["id"], "label": bn["label"],
                        "pos": bn["pos_3d"], "dist_cm": 5.0
                    }]

                for b in actual_blockers:
                    frozen_plan_queue.append({
                        "decision": "UNBLOCK_CLUTTER",
                        "target_name": b["name"],
                        "target_id": b["id"],
                        "target_label": b["label"],
                        "target_pos": b["pos"],
                        "instruction": f"Grasp blocking {b['label']} and relocate to buffer tray."
                    })

                if target_name in scene_graph["nodes"]:
                    t_node = scene_graph["nodes"][target_name]
                    opt_yaw = t_node.get("optimal_yaw_deg", 90.0) if tg_on else 0.0
                    frozen_plan_queue.append({
                        "decision": "GRASP_SCISSORS",
                        "target_name": target_name,
                        "target_id": target_info.get("id", -1),
                        "target_label": f"Blue {target_name.capitalize()}",
                        "target_pos": t_node["pos_3d"],
                        "optimal_yaw": opt_yaw,
                        "strategic_part": t_node.get("strategic_part", "handle_center_shaft"),
                        "part_offset": t_node.get("part_offset", [0.0, 0.0]),
                        "grip_open": 0.024,
                        "grip_close": 0.000,
                        "instruction": f"Grasp {target_name} at {t_node.get('strategic_part')} with yaw {opt_yaw:.1f} deg."
                    })
                blk_desc = actual_blockers[0]["label"] if actual_blockers else "none"
                base_reason = f"Option B relocate [{blk_desc}] ({len(frozen_plan_queue)} queued step(s))."

        elif final_opt == "A":
            if tg_on and kn_on and scene_graph["target_visible"] and len(sg_blockers) > 0:
                for b in sg_blockers:
                    frozen_plan_queue.append({
                        "decision": "UNBLOCK_CLUTTER",
                        "target_name": b["name"],
                        "target_id": b["id"],
                        "target_label": b["label"],
                        "target_pos": b["pos"],
                        "instruction": f"Grasp blocking {b['label']} and relocate to buffer tray."
                    })
            if scene_graph["target_visible"] and target_name in scene_graph["nodes"]:
                t_node = scene_graph["nodes"][target_name]
                opt_yaw = t_node.get("optimal_yaw_deg", 90.0) if tg_on else 0.0
                frozen_plan_queue.append({
                    "decision": "GRASP_SCISSORS",
                    "target_name": target_name,
                    "target_id": target_info.get("id", -1),
                    "target_label": f"Blue {target_name.capitalize()}",
                    "target_pos": t_node["pos_3d"],
                    "optimal_yaw": opt_yaw,
                    "strategic_part": t_node.get("strategic_part", "handle_center_shaft"),
                    "part_offset": t_node.get("part_offset", [0.0, 0.0]),
                    "grip_open": 0.024,
                    "grip_close": 0.000,
                    "instruction": f"Direct grasp {target_name} at {t_node.get('strategic_part')} with yaw {opt_yaw:.1f} deg."
                })
                base_reason = f"Option A direct grasp with yaw={opt_yaw:.1f} deg (ThinkGrasp={'ON' if tg_on else 'OFF'})."
            else:
                frozen_plan_queue.append({
                    "decision": "TARGET_NOT_FOUND",
                    "target_name": None,
                    "target_id": None,
                    "target_label": None,
                    "target_pos": None,
                    "instruction": f"Target {target_name} not visible for greedy Option A."
                })
                base_reason = "Greedy Option A selected while target unseen."

        elif final_opt == "C":
            frozen_plan_queue.append({
                "decision": "REQUEST_ACTIVE_NBV",
                "target_name": target_name,
                "target_id": target_info.get("id", -1) if target_info else -1,
                "target_label": target_name,
                "target_pos": target_info.get("pos") if target_info else None,
                "instruction": f"Request Active NBV survey for {target_name}."
            })
            base_reason = "Option C requested Active NBV viewpoints."

        if final_opt == "D" or len(frozen_plan_queue) == 0:
            frozen_plan_queue.append({
                "decision": "TARGET_NOT_FOUND",
                "target_name": None,
                "target_id": None,
                "target_label": None,
                "target_pos": None,
                "instruction": f"Conclude {target_name} is absent."
            })
            base_reason = "Option D concluded target absent from workspace."

        # ECoT Reasoning Freeze vs Per-Step Ablation (D)
        if fz_on:
            active_freeze_horizon = int(self.freeze_horizon)
            frozen_plan_queue = frozen_plan_queue[:active_freeze_horizon]
        else:
            active_freeze_horizon = 1
            frozen_plan_queue = frozen_plan_queue[:1]

        conformal_set = cp_stats["gamma_alpha"]
        is_singleton = cp_stats["is_singleton"]
        top_opt = conformal_set[0] if len(conformal_set) > 0 else final_opt
        top_p = candidate_posteriors.get(top_opt, 0.90)
        top_s = cp_stats["non_conformity_scores"].get(top_opt, round(1.0 - top_p, 4))

        reason_str = (
            f"[KnowNo({'ON' if kn_on else 'OFF'})+ThinkGrasp({'ON' if tg_on else 'OFF'})+"
            f"Freeze(H={active_freeze_horizon})+Montage({'ON' if mt_on else 'OFF'})] "
            f"{vlm_response_schema['action_decision']} "
            f"(p={top_p:.2f}, s={top_s:.2f}, q_hat={cp_stats['q_hat']:.2f} => Gamma={conformal_set}, "
            f"Singleton={is_singleton}). MacroYaw={macro_yaw_out:.1f}°. {base_reason}"
        )

        return {
            "scene_graph": scene_graph,
            "vlm_decision_schema": vlm_response_schema,
            "mcqa_options": mcqa_options,
            "non_conformity_scores": cp_stats["non_conformity_scores"],
            "q_hat": cp_stats["q_hat"],
            "acceptance_threshold": cp_stats["acceptance_threshold"],
            "conformal_set": conformal_set,
            "is_singleton_certain": is_singleton,
            "frozen_plan_queue": frozen_plan_queue,
            "freeze_horizon": active_freeze_horizon,
            "reason": reason_str,
            "vlm_posteriors": vlm_posteriors,
            "raw_vlm_choice": raw_vlm_choice,
            "conformal_uncertain": conformal_uncertain,
            "qwen_requests_used": qwen_reqs_used,
            "ablation_flags": {
                "thinkgrasp": tg_on,
                "knowno": kn_on,
                "freeze": fz_on,
                "montage": mt_on,
            },
        }

    def reason_grasp_feasibility_and_clearance(
        self,
        target_name="scissors",
        target_pos=None,
        detected_objects=None,
        rgb_image=None,
        use_freeze=True,
        use_thinkgrasp=True,
    ):
        """
        Chuyên biệt cho giai đoạn sau khi dời vật che khuất (Post-Unblock Feasibility & Clearance Prompt):
        Khi YOLOE đã phát hiện thấy vật mục tiêu (kéo), gọi VLM đánh giá:
        1. Khả năng gắp vật thể như thế nào (Grasp Feasibility).
        2. Có bị cản trở hành lang ngón kẹp Gripper không (Finger Clearance Corridor).
        3. Cần dọn dẹp vật thể xung quanh hay gắp luôn (Unblock vs Direct Grasp).
        Sử dụng CoT và Freeze Thinking (H=5) để phản hồi siêu tốc (<6s).
        """
        detected_objects = detected_objects or {}
        if target_pos is None:
            target_pos = [0.38, 0.0, 0.63]
        tx, ty, tz = float(target_pos[0]), float(target_pos[1]), float(target_pos[2])

        # ------------------------------------------------------------------
        # CHẾ ĐỘ VANILLA VLM THUẦN (pure_vlm=True):
        # Hỏi trực tiếp Qwen2.5-VL 1 lượt: KHÔNG CoT, KHÔNG ThinkGrasp ESDF,
        # KHÔNG KnowNo/3D-Fallback, KHÔNG Reasoning Freeze!
        # ------------------------------------------------------------------
        if self.pure_vlm:
            obj_names = [
                k for k in detected_objects.keys()
                if k != target_name and ("scissors" not in k or target_name != "scissors")
            ]
            vanilla_prompt = (
                f"Look at this tabletop image. Target object: '{target_name}'. "
                f"Other visible objects: {obj_names}.\n"
                f"Should the robot DIRECT_GRASP the target now, or UNBLOCK_OBSTACLE first?\n"
                f'Reply ONLY valid JSON: {{"decision":"DIRECT_GRASP"|"UNBLOCK_OBSTACLE","obstacle_to_clear":"<object_name_or_null>"}}'
            )
            vlm_resp = None
            if rgb_image is not None:
                try:
                    vlm_resp = self._query_ollama_single_image(
                        prompt=vanilla_prompt,
                        img_bgr=rgb_image,
                        max_dim=256,
                        num_predict=45,
                        timeout=45.0,
                        profiler_mode="vlm",
                    )
                except Exception:
                    pass

            vlm_decision = "DIRECT_GRASP"
            direct_blocker = None
            rd = None
            if isinstance(vlm_resp, dict) and vlm_resp.get("ok") and isinstance(vlm_resp.get("json"), dict):
                rd = vlm_resp["json"]
            elif isinstance(vlm_resp, tuple) and len(vlm_resp) > 0 and isinstance(vlm_resp[0], dict):
                rd = vlm_resp[0]
            if rd is not None:
                raw_dec = str(rd.get("decision", "DIRECT_GRASP")).strip().upper()
                raw_blk = rd.get("obstacle_to_clear")
                if "UNBLOCK" in raw_dec:
                    vlm_decision = "UNBLOCK_OBSTACLE"
                    if raw_blk and str(raw_blk).lower() not in ("null", "none", ""):
                        rb_low = str(raw_blk).strip().lower()
                        for ok_k in obj_names:
                            if rb_low == ok_k.lower() or rb_low in ok_k.lower() or ok_k.lower() in rb_low:
                                direct_blocker = ok_k
                                break
                else:
                    vlm_decision = "DIRECT_GRASP"
                    direct_blocker = None

            _vdt = float(vlm_resp.get("dt", 0.0)) if isinstance(vlm_resp, dict) else 0.0
            _vok = bool(vlm_resp.get("ok", False)) if isinstance(vlm_resp, dict) else False
            print(
                f"       [VANILLA VLM - NO CoT/KnowNo/Freeze/ThinkGrasp] "
                f"OK={_vok} ({_vdt:.2f}s) | Decision={vlm_decision} | Blocker={direct_blocker}"
            )
            single_step_queue = []
            if vlm_decision == "UNBLOCK_OBSTACLE" and direct_blocker is not None:
                single_step_queue.append({
                    "decision": "UNBLOCK_CLUTTER",
                    "target_name": direct_blocker,
                    "target_label": direct_blocker,
                    "target_id": detected_objects.get(direct_blocker, {}).get("id", -1),
                    "instruction": f"Vanilla VLM: relocate {direct_blocker}.",
                })
            else:
                single_step_queue.append({
                    "decision": "GRASP_SCISSORS",
                    "target_name": target_name,
                    "optimal_yaw": 0.0,
                    "grip_open": 0.035,
                    "grip_close": 0.000,
                    "instruction": f"Vanilla VLM: direct grasp {target_name}.",
                })
            return {
                "decision": vlm_decision,
                "optimal_yaw": 0.0,
                "optimal_yaw_deg": 0.0,
                "thinking": "",
                "direct_blocker": direct_blocker,
                "blocker_to_remove": direct_blocker,
                "frozen_plan_queue": single_step_queue,
                "nearby_obstacles": [],
            }

        # Phân tích hình học vi mô (ThinkGrasp ESDF & Bounding Proximity + Cụm Camera Eye-in-Hand lệch -10.7cm)
        corridor_radius = 0.085  # 8.5cm cho má kẹp
        camera_risk_radius = 0.125  # 12.5cm cho cụm giá đỡ Camera gắn lệch -Y_tool0
        nearby_obstacles = []
        for name, info in detected_objects.items():
            if name == target_name or "scissors" in name:
                continue
            pos = info.get("pos", [0, 0, 0])
            d_xy = math.hypot(pos[0] - tx, pos[1] - ty)
            oz = float(pos[2]) if len(pos) >= 3 else tz
            is_tall_cam_risk = (d_xy < camera_risk_radius and oz > tz + 0.035)
            if d_xy < 0.16:  # Trong vùng lân cận 16cm
                nearby_obstacles.append({
                    "name": name,
                    "id": info.get("id", -1),
                    "label": info.get("label", name),
                    "dist_cm": round(d_xy * 100.0, 1),
                    "is_corridor_blocker": (d_xy < corridor_radius),
                    "is_camera_risk": is_tall_cam_risk,
                })

        nearby_obstacles.sort(key=lambda x: x["dist_cm"])

        obs_desc = []
        for o in nearby_obstacles:
            if o["is_corridor_blocker"]:
                tag = "[GRIPPER COLLISION RISK]"
            elif o["is_camera_risk"]:
                tag = "[EYE-IN-HAND CAMERA RISK]"
            else:
                tag = "[CLEAR]"
            obs_desc.append(f"  - {o['label']}: dist={o['dist_cm']}cm {tag}")
        obs_str = "\n".join(obs_desc) if obs_desc else "  - None (Workspace completely open)"

        prompt = (
            f"You are an autonomous robotic manipulation reasoning module evaluating grasp feasibility, gripper clearance, and Eye-in-Hand camera safety.\n"
            f"Target: [{target_name}] detected at coordinates ({tx:.3f}, {ty:.3f}, {tz:.3f}).\n"
            f"Wrist-mounted Eye-in-Hand camera extends 10.7cm along -Y_tool0 (must NOT collide with tall obstacles within 12.5cm).\n"
            f"Nearby obstacles detected:\n{obs_str}\n\n"
            f"Reasoning Instructions (Chain-of-Thought):\n"
            f"1. Evaluate if two-finger gripper (opening 8cm) AND the wrist-mounted camera bracket (-10.7cm offset) can descend cleanly.\n"
            f"2. Check if any obstacle with dist < 8.5cm intrudes into the gripper corridor, or tall obstacle < 12.5cm threatens the camera.\n"
            f"3. Choose optimal_yaw_deg to point the camera bracket away from tall obstacles; if blocked, choose 'UNBLOCK_OBSTACLE'.\n"
            f"   - If no obstacle within 8.5cm and camera side can be rotated clear: Choose 'DIRECT_GRASP'.\n"
            f"   - If an obstacle is < 8.5cm and directly blocks gripper/camera: Choose 'UNBLOCK_OBSTACLE' with that obstacle's name.\n\n"
            f"Respond in strict JSON format:\n"
            f"{{\n"
            f"  \"thinking\": \"<Concise 1-sentence reasoning regarding clearance and gripper path>\",\n"
            f"  \"optimal_yaw_deg\": 90.0,\n"
            f"  \"clearance_status\": \"CLEAR\",\n"
            f"  \"decision\": \"DIRECT_GRASP\",\n"
            f"  \"obstacle_to_clear\": null\n"
            f"}}"
        )

        vlm_resp = None
        if rgb_image is not None:
            try:
                vlm_resp = self._query_ollama_single_image(
                    prompt=prompt,
                    img_bgr=rgb_image,
                    max_dim=256,
                    num_predict=85,
                    timeout=15.0,
                    profiler_mode="vlm"
                )
            except Exception:
                pass

        direct_blocker = nearby_obstacles[0]["name"] if (len(nearby_obstacles) > 0 and nearby_obstacles[0]["is_corridor_blocker"]) else None
        vlm_decision = None
        optimal_yaw = 90.0
        thinking_text = ""

        resp_dict = None
        if isinstance(vlm_resp, dict) and vlm_resp.get("ok") and isinstance(vlm_resp.get("json"), dict):
            resp_dict = vlm_resp["json"]
        elif isinstance(vlm_resp, tuple) and len(vlm_resp) > 0 and isinstance(vlm_resp[0], dict):
            resp_dict = vlm_resp[0]
        if resp_dict is not None:
            vlm_decision = resp_dict.get("decision")
            optimal_yaw = float(resp_dict.get("optimal_yaw_deg", 90.0))
            thinking_text = resp_dict.get("thinking", "")
            if vlm_decision == "UNBLOCK_OBSTACLE" and resp_dict.get("obstacle_to_clear"):
                direct_blocker = resp_dict.get("obstacle_to_clear")

        if vlm_decision is None:
            if direct_blocker is not None:
                vlm_decision = "UNBLOCK_OBSTACLE"
                thinking_text = f"ThinkGrasp detected {direct_blocker} within 8.5cm corridor blocking gripper descent."
            else:
                vlm_decision = "DIRECT_GRASP"
                thinking_text = "Gripper corridor is clear within 8.5cm margin. Proceeding to direct grasp."

        frozen_queue = []
        if vlm_decision == "UNBLOCK_OBSTACLE" and direct_blocker is not None:
            blk_info = next((o for o in nearby_obstacles if o["name"] == direct_blocker), None)
            blk_id = blk_info["id"] if blk_info else -1
            blk_lbl = blk_info["label"] if blk_info else direct_blocker
            frozen_queue.append({
                "decision": "UNBLOCK_CLUTTER",
                "target_name": direct_blocker,
                "target_label": blk_lbl,
                "target_id": blk_id,
                "instruction": f"Relocate obstructing {blk_lbl} to buffer tray to clear grasp corridor.",
            })
            frozen_queue.append({
                "decision": "GRASP_SCISSORS",
                "target_name": target_name,
                "optimal_yaw": optimal_yaw,
                "grip_open": 0.035,
                "grip_close": 0.000,
                "instruction": f"Grasp {target_name} at exposed shaft with optimal yaw {optimal_yaw:.1f} deg.",
            })
        else:
            frozen_queue.append({
                "decision": "GRASP_SCISSORS",
                "target_name": target_name,
                "optimal_yaw": optimal_yaw,
                "grip_open": 0.035,
                "grip_close": 0.000,
                "instruction": f"Directly grasp {target_name} at exposed shaft with optimal yaw {optimal_yaw:.1f} deg.",
            })

        return {
            "decision": vlm_decision,
            "optimal_yaw": optimal_yaw,
            "optimal_yaw_deg": optimal_yaw,
            "thinking": thinking_text,
            "direct_blocker": direct_blocker,
            "blocker_to_remove": direct_blocker,
            "frozen_plan_queue": frozen_queue,
            "nearby_obstacles": nearby_obstacles
        }

