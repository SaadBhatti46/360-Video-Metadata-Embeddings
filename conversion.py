import cv2
import numpy as np
from datetime import datetime, timezone
from pathlib import Path
import os
import json
import pytesseract
import ffmpeg
import sys

# ✅ Normalize paths for JSON output (Windows style)
def normalize_path(path):
    return str(path).replace("\\", "/")

# Set the path to Tesseract executable
pytesseract.pytesseract.tesseract_cmd = r'G:/Jose Martin/tesseract/tesseract.exe'  # Update if different

def convert_to_mp4(input_file, output_file):
    try:
        if not os.path.exists(input_file):
            raise FileNotFoundError(f"Input file {input_file} does not exist")
        
        print(f"Starting conversion of {input_file} to {output_file}...")
        
        stream = ffmpeg.input(input_file)
        stream = ffmpeg.output(stream, output_file, vcodec='libx264', preset='ultrafast', f='mp4')
        process = stream.run_async(pipe_stderr=True, overwrite_output=True)

        for line in process.stderr:
            line = line.decode('utf-8').strip()
            if line:
                print(line)
        
        process.wait()
        
        if process.returncode == 0:
            print(f"✅ Successfully converted {input_file} to {output_file}")
            return True
        else:
            print(f"❌ Conversion failed for {input_file}")
            return False

    except ffmpeg.Error as e:
        print(f"FFmpeg error converting {input_file}: {e.stderr.decode()}")
        return False
    except Exception as e:
        print(f"Error converting {input_file}: {str(e)}")
        return False

def extract_distance_from_frame(frame):
    height, width = frame.shape[:2]
    right_half = frame[:, width // 2:]

    roi_top = int(height * 0.75)
    roi_bottom = int(height * 0.95)
    roi_left = int(right_half.shape[1] * 0.40)
    roi_right = int(right_half.shape[1] * 0.70)

    ocr_region = right_half[roi_top:roi_bottom, roi_left:roi_right]

    hsv = cv2.cvtColor(ocr_region, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([100, 150, 50])
    upper_blue = np.array([140, 255, 255])
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    blue_region = cv2.bitwise_and(ocr_region, ocr_region, mask=blue_mask)

    gray = cv2.cvtColor(blue_region, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    custom_config = "--psm 7 -c tessedit_char_whitelist=0123456789."
    distance_text = pytesseract.image_to_string(thresh, config=custom_config).strip()

    print(f"Raw OCR output: '{distance_text}'")
    try:
        return float(distance_text.replace(' ', ''))
    except ValueError:
        return "not detected"

def save_image_safe(path, image):
    """Try to save image and warn if it fails."""
    try:
        saved = cv2.imwrite(path, image)
        if not saved:
            print(f"❌ Failed to save image: {path}")
        else:
            print(f"✅ Saved image: {path}")
        return saved
    except Exception as e:
        print(f"❌ Error saving image {path}: {e}")
        return False

def process_single_video(video_path, output_folder):
    saved_images_count = 0
    try:
        cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            print(f"❌ Could not open video file: {video_path}")
            return 0

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if fps <= 0 or not np.isfinite(fps):
            print(f"❌ Invalid FPS value ({fps}) for video: {video_path}")
            cap.release()
            return 0

        frame_count = 0
        consecutive_similar_frames = 0
        min_pause_duration = int(fps * 0.5)  # 0.5 seconds
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        is_pause = False
        log_file = os.path.join(output_folder, f"{video_name}_pause_log.txt")

        ret, prev_frame = cap.read()
        if not ret or prev_frame is None:
            print(f"❌ Could not read first frame from: {video_path}")
            cap.release()
            return 0

        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        print(f"▶ Processing video: {video_name}")
        print(f"   Total frames: {total_frames}, FPS: {fps:.2f}")

        with open(log_file, 'w') as f:
            f.write("[\n")

            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                try:
                    curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    diff = cv2.absdiff(prev_gray, curr_gray)
                    motion_score = np.mean(diff)
                    
                    if motion_score < 2.0:
                        consecutive_similar_frames += 1
                        if consecutive_similar_frames >= min_pause_duration and not is_pause:
                            pause_start_frame = frame_count - consecutive_similar_frames
                            seconds = pause_start_frame / fps
                            timestamp = datetime.fromtimestamp(seconds, tz=timezone.utc).strftime('%H_%M_%S_%f')[:-3]
                            screenshot_base_name = f"{video_name}_pause_at_{timestamp}"

                            height, width = frame.shape[:2]
                            
                            left_frame = frame[:, :width//2]
                            right_frame = frame[:, width//2:]
                            top_frame = frame[:height//2, :]
                            bottom_frame = frame[height//2:, :]

                            left_path = os.path.join(output_folder, f"{screenshot_base_name}_left.jpg")
                            right_path = os.path.join(output_folder, f"{screenshot_base_name}_right.jpg")
                            top_path = os.path.join(output_folder, f"{screenshot_base_name}_top.jpg")
                            bottom_path = os.path.join(output_folder, f"{screenshot_base_name}_bottom.jpg")

                            if save_image_safe(left_path, left_frame): saved_images_count += 1
                            if save_image_safe(right_path, right_frame): saved_images_count += 1
                            if save_image_safe(top_path, top_frame): saved_images_count += 1
                            if save_image_safe(bottom_path, bottom_frame): saved_images_count += 1

                            horizontal_stitch = np.hstack((left_frame, right_frame))
                            vertical_stitch = np.vstack((top_frame, bottom_frame))

                            h_path = os.path.join(output_folder, f"{screenshot_base_name}_horizontal.jpg")
                            v_path = os.path.join(output_folder, f"{screenshot_base_name}_vertical.jpg")

                            if save_image_safe(h_path, horizontal_stitch): saved_images_count += 1
                            if save_image_safe(v_path, vertical_stitch): saved_images_count += 1

                            distance = extract_distance_from_frame(frame)

                            print(f"⏸ Pause detected at {timestamp.replace('_', ':')} "
                                  f"(Duration: {consecutive_similar_frames/fps:.2f}s), Distance: {distance}")
                            
                            pause_data = {
                                "image_path_left": normalize_path(left_path),
                                "image_path_right": normalize_path(right_path),
                                "image_path_top": normalize_path(top_path),
                                "image_path_bottom": normalize_path(bottom_path),
                                "image_path_horizontal_stitch": normalize_path(h_path),
                                "image_path_vertical_stitch": normalize_path(v_path),
                                "paused_time_seconds": round(seconds, 2),
                                "distance_meters": distance
                            }
                            f.write(json.dumps(pause_data, indent=2))
                            if frame_count < total_frames - 1:
                                f.write(",\n")
                            else:
                                f.write("\n")
                            is_pause = True
                    else:
                        if is_pause:
                            is_pause = False
                        consecutive_similar_frames = 0

                    prev_gray = curr_gray
                    frame_count += 1

                    if frame_count % 100 == 0:
                        progress = (frame_count / total_frames) * 100
                        print(f"Progress: {progress:.1f}%", end='\r')

                except cv2.error as e:
                    print(f"❌ Error processing frame {frame_count}: {e}")
                    continue

            f.write("]\n")

        print(f"\n✅ Finished processing {video_name} — Saved {saved_images_count} images.")
        cap.release()
        return saved_images_count

    except Exception as e:
        print(f"❌ Unexpected error processing video {video_path}: {e}")
        return saved_images_count
    finally:
        if 'cap' in locals() and cap is not None:
            cap.release()

def detect_video_pauses(video_folder, output_folder):
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    temp_folder = os.path.join(output_folder, "temp_mp4")
    Path(temp_folder).mkdir(parents=True, exist_ok=True)

    video_files = [f for f in os.listdir(video_folder) if f.lower().endswith(('.mp4', '.avi', '.mov', '.insv', '.lrv'))]
    
    total_saved = 0
    for video_file in video_files:
        video_path = os.path.join(video_folder, video_file)
        video_ext = os.path.splitext(video_file)[1].lower()

        if video_ext in ('.lrv', '.insv'):
            output_mp4 = os.path.join(temp_folder, f"{os.path.splitext(video_file)[0]}.mp4")
            if convert_to_mp4(video_path, output_mp4):
                video_path = output_mp4
            else:
                print(f"⚠ Skipping {video_file} due to conversion failure")
                continue

        total_saved += process_single_video(video_path, output_folder)

    for temp_file in os.listdir(temp_folder):
        os.remove(os.path.join(temp_folder, temp_file))
    os.rmdir(temp_folder)

    print(f"\n📸 TOTAL images saved in this run: {total_saved}")

def main():
    # ✅ Always use user home directory for saving
    base_output_folder = Path.home() / "pause_screenshots"
    base_output_folder.mkdir(parents=True, exist_ok=True)

    # Video folder still relative to script location
    current_dir = Path(__file__).parent.absolute()
    video_folder = current_dir / "video"

    run_folder_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_folder = base_output_folder / run_folder_name
    output_folder.mkdir(parents=True, exist_ok=True)

    if not video_folder.exists():
        print(f"❌ Video folder not found at {video_folder}")
        return
    
    print(f"🏠 Current directory: {current_dir}")    
    print(f"🎥 Processing videos from: {video_folder}")
    print(f"💾 Saving screenshots to: {output_folder}")
    
    detect_video_pauses(str(video_folder), str(output_folder))

if __name__ == "__main__":
    main()
