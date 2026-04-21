# from ultralytics import YOLO
# import cv2

# def run_pose_detection():
    
#     """
#     Runs real-time human pose detection using YOLO model on webcam feed.
#     """
#     # Load a pretrained YOLO pose model (e.g., 'yolov8n-pose.pt' for nano version)
#     # Use a more recent model like 'yolo26n-pose.pt' for the latest performance
    
#     model = YOLO("yolo26n-pose.pt")

#     # Open the webcam (source=0 is typically the built-in webcam)
#     cap = cv2.VideoCapture(0)

#     if not cap.isOpened():
#         print("Error: Could not open webcam.")
#         return

#     print("Webcam opened successfully. press 'q' to exit.")

#     while cap.isOpened():
#         success, frame = cap.read()

#         if not success:
#             break

        
#         # Run YOLO pose estimation inference on the frame
#         # show=True displays the results in a window
#         result = model.predict(source=frame, show=True, conf=0.3, save=False)


#         # The 'show=True' argument from model.predict handles the cv2.imshow part
#         # Wait for a 'q' key press to exit the loop
#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break


#     # release the webcam and close all Opencv windows
#     cap.release()
#     cv2.destroyAllWindows()

# if __name__ == "__main__":
#     run_pose_detection()




# import cv2
# from ultralytics import YOLO

# def run_pose_detection():
#     model = YOLO("yolo26n-pose.pt")
#     cap = cv2.VideoCapture(0)

#     if not cap.isOpened():
#         print("Error: Could not open webcam.")
#         return

#     print("Webcam opened successfully. Press 'q' to exit.")
#     while cap.isOpened():
#         success, frame = cap.read()
#         if not success:
#             break

#         # Inference
#         results=model.predict(source=frame, show=True, conf=0.3, save=False, imgsz=320, verbose=False)

#         annotated_frame = results[0].plot()

#         cv2.imshow("YOLO Pose Detection", annotated_frame)

#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break

#     cap.release()
#     cv2.destroyAllWindows()

# # Trigger the function
# run_pose_detection()








import cv2
from ultralytics import YOLO

def run_pose_detection():
    # Load model
    model = YOLO("yolo26n-pose.pt")
    
    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Webcam opened successfully. Click the video window and press 'q' to exit.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success or frame is None:
            break

        # 1. Run inference (imgsz=320 makes it faster/smoother)
        # We set show=False to prevent the 'blinking' double-window effect
        results = model.predict(source=frame, show=False, conf=0.3, save=False, imgsz=320, verbose=False)

        # 2. Check if results exist to prevent IndexError
        if results and len(results) > 0:
            # Get the frame with skeletons drawn on it
            annotated_frame = results[0].plot()
            
            # 3. Show the frame in a single, stable window
            cv2.imshow("YOLO Pose Detection", annotated_frame)
        else:
            # If model fails to process a frame, show the raw webcam feed
            cv2.imshow("YOLO Pose Detection", frame)

        # 4. Exit logic: Click the window first, then press 'q'
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Exiting...")
            break

    # Clean up
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_pose_detection()