from ultralytics import YOLO
import cv2
import cvzone
import math
import time
from sort import *

cap=cv2.VideoCapture("car21.mp4")
model=YOLO("../yolo-weights/yolov8l.pt")
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
                  "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
                  "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
                  "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
                  "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
                  "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
                  "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
                  "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
                  "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
                  "teddy bear", "hair drier", "toothbrush"
                  ]
mask=cv2.imread('mask.png')

tracker=Sort(max_age=20,min_hits=3,iou_threshold=0.1)


new_frame=0
prev_frame=0
carcount=0
counted_id=[]
while True:
    ret,frame=cap.read()
    if not ret:
        print("no frame")
        break
    new_frame=time.time()
    detection = np.empty((0, 5))
    output=cv2.bitwise_and(frame,mask)
    results=model(output,conf=0.2,stream=True)
    for result in results:
        box=result.boxes

        for box in box:
            cls=classNames[int(box.cls[0])]
            conf=math.ceil(box.conf[0]*100)/100
            x1,y1,x2,y2=box.xyxy[0]
            x1,y1,x2,y2=int(x1),int(y1),int(x2),int(y2)

            label=f'{cls} {conf}'

            if cls=='car' or cls=='truck' or cls=='bus' or cls =='motorbike':

                arr=np.array([x1,y1,x2,y2,conf])
                detection=np.vstack((detection,arr))
                w=(x2-x1)/2
                cvzone.putTextRect(frame, label, (max(0,int(x1+w)), max(35,y1-10)), scale=0.6, thickness=1, colorT=(255, 255, 255),
                                   colorR=(0, 0, 0),offset=3)

    cv2.line(frame, (385, 420), (900, 420), (255, 0, 0), 2)
    resulttracker=tracker.update(detection)
    for result in resulttracker:
        x1,y1,x2,y2,iad=result
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cvzone.cornerRect(frame,(x1,y1,x2-x1,y2-y1),l=4, rt=3, colorC=(0, 0, 0),colorR=(255,0,255))# convert to integers


        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        crossing_line=420
        offset=15
        if (crossing_line-offset)<cy<(crossing_line+offset) and iad not in counted_id:

            carcount+=1
            counted_id.append(iad)
    cv2.putText(frame,f"CarCount:{carcount}",(1050,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
    cv2.imshow('frame',frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):  # ESC to quit
        break
cap.release()
cv2.destroyAllWindows()


