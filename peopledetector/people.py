import cv2
from ultralytics import YOLO
import math
import numpy
from sort import *
import cvzone

cap=cv2.VideoCapture("mall_counting.mp4")
model=YOLO("../yolo-weights/yolov8n.pt")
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
trackers=Sort(max_age=20,min_hits=3,iou_threshold=0.3)
people_in,people_out=0,0
prev_y={}
counted_in=[]
counted_out=[]
while True:
    ret,frame=cap.read()
    if not ret:
        print("Can't receive frame")
        break
    result=model(frame,stream=True,conf=0.2)
    detection = np.empty((0, 5))
    for result in result:
        box=result.boxes
        for box in box:
            x1,y1,x2,y2=box.xyxy[0]
            x1,y1,x2,y2=int(x1),int(y1),int(x2),int(y2)
            cls=classNames[int(box.cls[0])]
            cnf=math.ceil(box.conf[0]*100)
            if cls=="person":

                w=x2-x1
                h=y2-y1
                arr=numpy.array([x1,y1,x2,y2,cnf])
                detection = numpy.vstack((detection,arr))

    cv2.line(frame,(0,420),(1280,420),(0,0,255),2)
    resulttracker=trackers.update(detection)

    for result in resulttracker:
        x1,y1,x2,y2,ida=result
        x1,y1,x2,y2=int(x1),int(y1),int(x2),int(y2)
        cvzone.cornerRect(frame, (x1, y1, x2 - x1, y2 - y1),
                          l=15, rt=1,colorC=(0, 102, 204) , colorR=(0, 51, 153))
        ##cvzone.putTextRect(frame, f"{ida}", (x1, y1 - 10), 1, 2, colorT=(255, 255, 255) , colorR=(0, 102, 204)    )

        xcen=(x2+x1)/2
        ycen=(y2+y1)/2
        cv2.circle(frame,(int(xcen),int(ycen)),5,(255,255,255),2)
        cy=420
        if ida in prev_y:
            if prev_y[ida] < cy <= ycen and ida not in counted_in:
                people_in+=1
                counted_in.append(ida)
            elif prev_y[ida]>cy>=ycen and ida not in counted_out:
                people_out+=1
                counted_out.append(ida)
        prev_y[ida]=ycen
    cv2.putText(frame, f'People in: {people_in} People out: {people_out}', (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (125, 0,0), 2)

    cv2.imshow('frame',frame)
    key = cv2.waitKey(1)  # wait indefinitely until a key is pressed

    if key == ord('q'):  # Quit on 'q'
        break
    elif key == ord('n'):  # Move to next frame on 'n'
        continue

